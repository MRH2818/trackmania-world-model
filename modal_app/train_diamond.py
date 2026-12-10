"""Modal app for training a Trackmania DIAMOND world model with TensorBoard + JSONL logging.

Default GPU config: 2x NVIDIA H100 (8 CPU, 64 GiB RAM, ~$8.45/hr) — the cheapest
Modal configuration that completes full 300-epoch `proto` training in < 9 hours.
Other presets (`L40S:4`, `A100-40GB:4`, `H100:4`, `L40S`, `L4`) are selectable via `--gpu`.

Logging (no W&B required):
    All DIAMOND metrics & sample images are automatically captured via a `sitecustomize.py`
    shim into the persistent Modal Volume under `/runs/<run_name>/`:
      - TensorBoard logs : /runs/<run_name>/tb/
      - JSONL metrics    : /runs/<run_name>/metrics.jsonl
      - Sample PNGs      : /runs/<run_name>/samples/
      - Live TensorBoard : `modal serve modal_app/train_diamond.py`

Usage:
    # 1. Authenticate Modal once
    modal setup

    # 2. Upload raw HDF5s (keeps local data/raw_hdf5 strictly read-only)
    modal volume create trackmania-diamond-vol
    modal volume put trackmania-diamond-vol data/raw_hdf5 /data/raw_hdf5

    # 3. Build DIAMOND dataset remotely using zero-copy symlinks & verify all 2,201 episodes
    modal run modal_app/train_diamond.py --mode build-dataset
    modal run modal_app/train_diamond.py --mode verify

    # 4. Launch training detached (auto-resumes if checkpoints exist)
    modal run --detach modal_app/train_diamond.py --mode train --gpu H100:2 --run-name a01_proto --preset proto --epochs 300

    # 5. Monitor progress (CLI metrics + checkpoints) or open live TensorBoard in browser
    modal run modal_app/train_diamond.py --mode status --run-name a01_proto
    modal serve modal_app/train_diamond.py

    # 6. Download the trained checkpoint when finished
    modal volume get trackmania-diamond-vol /runs/a01_proto/checkpoints/agent.pt ./agent.pt
"""

from __future__ import annotations

import base64
import hmac
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import threading
import traceback
from typing import Any, Dict, List, Optional

import modal

APP_NAME = "trackmania-diamond-train"
VOLUME_NAME = "trackmania-diamond-vol"
CONTROL_SECRET_NAME = "tm-control-api-secret"
VOL_MOUNT_POSIX = "/vol"
VOL_MOUNT = Path(VOL_MOUNT_POSIX)
DIAMOND_DIR_POSIX = "/opt/diamond"
DIAMOND_DIR = Path(DIAMOND_DIR_POSIX)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Right-sized Modal GPU presets (Modal bills GPU, CPU, and RAM separately).
# H100:2 is the cheapest configuration that reliably finishes full 300-epoch proto training in < 9h.
GPU_PRESETS: Dict[str, Dict[str, Any]] = {
    "H100:2": {
        "gpu": "H100:2",
        "cpu": 8.0,
        "memory": 65536,  # 64 GiB
        "batch_size_denoiser": 32,
        "batch_size_upsampler": 8,
        "grad_acc_steps": 2,  # global bs: 128 denoiser, 32 upsampler
        "num_workers": 4,
        "est_hourly_usd": 8.45,
    },
    "L40S:4": {
        "gpu": "L40S:4",
        "cpu": 8.0,
        "memory": 65536,
        "batch_size_denoiser": 16,
        "batch_size_upsampler": 4,
        "grad_acc_steps": 2,
        "num_workers": 4,
        "est_hourly_usd": 8.35,
    },
    "A100-40GB:4": {
        "gpu": "A100-40GB:4",
        "cpu": 8.0,
        "memory": 65536,
        "batch_size_denoiser": 16,
        "batch_size_upsampler": 4,
        "grad_acc_steps": 2,
        "num_workers": 4,
        "est_hourly_usd": 8.95,
    },
    "H100:4": {
        "gpu": "H100:4",
        "cpu": 16.0,
        "memory": 131072,
        "batch_size_denoiser": 16,
        "batch_size_upsampler": 4,
        "grad_acc_steps": 2,
        "num_workers": 4,
        "est_hourly_usd": 17.58,
    },
    "L40S": {
        "gpu": "L40S",
        "cpu": 4.0,
        "memory": 32768,
        "batch_size_denoiser": 32,
        "batch_size_upsampler": 8,
        "grad_acc_steps": 4,
        "num_workers": 4,
        "est_hourly_usd": 2.23,
    },
    "L4": {
        "gpu": "L4",
        "cpu": 4.0,
        "memory": 32768,
        "batch_size_denoiser": 16,
        "batch_size_upsampler": 4,
        "grad_acc_steps": 4,
        "num_workers": 4,
        "est_hourly_usd": 1.08,
    },
}

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

diamond_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git",
        "ffmpeg",
        "libgl1",
        "libglib2.0-0",
        "libsdl2-2.0-0",
    )
    .pip_install(
        "torch==2.4.1",
        "torchvision==0.19.1",
        "gymnasium==0.29.1",
        "ale-py==0.9.0",
        "h5py==3.11.0",
        "huggingface-hub==0.17.2",
        "hydra-core==1.3",
        "numpy==1.26.0",
        "opencv-python-headless==4.10.0.84",
        "pillow==10.3.0",
        "pygame==2.5.2",
        "tensorboard>=2.17.0",
        "torcheval==0.0.7",
        "tqdm==4.66.4",
        "wandb==0.17.0",
        "PyYAML>=6.0",
    )
    .run_commands(
        f"git clone --branch csgo --single-branch --depth 1 https://github.com/eloialonso/diamond.git {DIAMOND_DIR_POSIX}",
        # Allow continuous gravity_scale/speed_scale floats in 6-dim Trackmania action vectors
        f"""python -c "p='{DIAMOND_DIR_POSIX}/src/models/diffusion/inner_model.py'; s=open(p).read(); old=' and set(act.unique().tolist()).issubset(set([0, 1]))'; assert old in s, 'expected assertion not found'; open(p,'w').write(s.replace(old, '', 1))" """,
        # Raise DDP NCCL timeout from 10m default to 1h so rank-0 evaluation never trips watchdog
        f"""python -c "import pathlib, re; root=pathlib.Path('{DIAMOND_DIR_POSIX}/src'); ps=[p for p in root.rglob('*.py') if 'init_process_group(' in p.read_text()]; assert ps, 'init_process_group not found'; [p.write_text('import datetime; ' + re.sub(r'init_process_group\\(([^)]*)\\)', r'init_process_group(\\1, timeout=datetime.timedelta(hours=1))', p.read_text())) for p in ps if 'timeout=' not in p.read_text()]" """,
    )
    .add_local_file(
        REPO_ROOT / "configs" / "diamond_trackmania.yaml",
        remote_path=f"{DIAMOND_DIR_POSIX}/config/env/trackmania.yaml",
    )
    .add_local_file(
        REPO_ROOT / "configs" / "agent_trackmania_proto.yaml",
        remote_path=f"{DIAMOND_DIR_POSIX}/config/agent/trackmania_proto.yaml",
    )
    .add_local_file(
        REPO_ROOT / "configs" / "agent_trackmania_full.yaml",
        remote_path=f"{DIAMOND_DIR_POSIX}/config/agent/trackmania_full.yaml",
    )
    .add_local_dir(
        REPO_ROOT / "src",
        remote_path="/opt/tm_wm/src",
    )
)

rclone_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "unzip", "ca-certificates")
    .run_commands(
        "curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip",
        "unzip -q /tmp/rclone.zip -d /tmp/rclone_extract",
        "install -m 0755 /tmp/rclone_extract/rclone-*-linux-amd64/rclone /usr/local/bin/rclone",
        "rm -rf /tmp/rclone.zip /tmp/rclone_extract",
    )
)

web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]")

with web_image.imports():
    from fastapi import Request
    from fastapi.responses import JSONResponse


def _start_periodic_commit(stop_event: threading.Event, interval_sec: int = 300) -> threading.Thread:
    """Periodically commit checkpoints & TensorBoard/JSONL logs to the Modal Volume."""

    def _loop() -> None:
        while not stop_event.wait(interval_sec):
            try:
                volume.commit()
                print("[modal] Committed volume checkpoints & metrics.", flush=True)
            except Exception as exc:
                print(f"[modal] Warning: periodic volume.commit() failed: {exc}", flush=True)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


@app.function(
    image=diamond_image,
    gpu="H100:2",
    cpu=8.0,
    memory=65536,  # 64 GiB RAM
    timeout=86400,  # 24h max Modal timeout; re-run with same --run-name to auto-resume
    volumes={VOL_MOUNT_POSIX: volume},
)
def train_diamond(
    run_name: str = "a01_proto",
    dataset_name: str = "diamond_trackmania",
    preset: str = "proto",
    epochs: int = 300,
    batch_size_denoiser: int = 32,
    batch_size_upsampler: int = 8,
    grad_acc_steps: int = 2,
    num_workers: int = 4,
    compile_wm: bool = False,
    resume: bool = True,
    extra_args: str = "",
) -> str:
    """Train DIAMOND (denoiser + 5x upsampler) with PyTorch DDP and TensorBoard/JSONL logging."""
    if preset not in ("proto", "full"):
        raise ValueError(f"preset must be 'proto' or 'full', got {preset!r}")

    volume.reload()
    dataset_root = VOL_MOUNT / "data" / dataset_name
    low_res_dir = dataset_root / "low_res"
    full_res_dir = dataset_root / "full_res"

    # Fail fast before burning GPU time if dataset is missing
    if not (low_res_dir / "train" / "info.pt").exists() or not full_res_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_root}.\n"
            f"Expected:\n"
            f"  {low_res_dir / 'train' / 'info.pt'}\n"
            f"  {full_res_dir}\n"
            f"Upload raw HDF5s and build remotely first:\n"
            f"  modal volume put {VOLUME_NAME} data/raw_hdf5 /data/raw_hdf5\n"
            f"  modal run modal_app/train_diamond.py --mode build-dataset"
        )

    run_dir = VOL_MOUNT / "runs" / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_state = ckpt_dir / "state.pt"
    should_resume = bool(resume and ckpt_state.exists())
    if not should_resume and run_dir.exists():
        # DIAMOND's Trainer.__init__ calls mkdir(exist_ok=False) for checkpoints/, config/, src/, etc.
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = [
        "python",
        "src/main.py",
        "env=trackmania",
        f"agent=trackmania_{preset}",
        f"env.path_data_low_res={low_res_dir}",
        f"env.path_data_full_res={full_res_dir}",
        "common.devices=all",
        f"common.resume={str(should_resume)}",
        f"training.num_final_epochs={epochs}",
        f"training.num_workers_data_loaders={num_workers}",
        f"training.compile_wm={str(compile_wm)}",
        f"denoiser.training.batch_size={batch_size_denoiser}",
        f"denoiser.training.grad_acc_steps={grad_acc_steps}",
        f"upsampler.training.batch_size={batch_size_upsampler}",
        f"upsampler.training.grad_acc_steps={grad_acc_steps}",
        # Use offline so DIAMOND still invokes wandb.log() for our local TensorBoard/JSONL shim
        "wandb.mode=offline",
        f"hydra.run.dir={run_dir}",
    ]

    env = os.environ.copy()
    env.setdefault("NCCL_DEBUG", "WARN")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("NVIDIA_TF32_OVERRIDE", "1")
    env.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "3600")
    env["PYTHONWARNINGS"] = "ignore::FutureWarning,ignore::UserWarning"
    # Activate sitecustomize.py -> LocalMetricLogger (TensorBoard + JSONL + PNG samples)
    env["TM_LOCAL_LOG_DIR"] = str(run_dir)
    prev_pythonpath = env.get("PYTHONPATH", "")
    shim_dir = "/opt/tm_wm/src/diamond_patch"
    env["PYTHONPATH"] = f"{shim_dir}:{prev_pythonpath}" if prev_pythonpath else shim_dir

    if "evaluation.every" not in extra_args:
        cmd.append("evaluation.every=50")
    if extra_args.strip():
        cmd.extend(shlex.split(extra_args))

    print(
        f"[modal] Logging: TensorBoard ({run_dir / 'tb'}), JSONL ({run_dir / 'metrics.jsonl'}), "
        f"Samples ({run_dir / 'samples'})",
        flush=True,
    )
    print(f"[modal] Launching DIAMOND training (resume={should_resume})", flush=True)
    print(f"[modal] Command: {' '.join(cmd)}", flush=True)

    stop_event = threading.Event()
    # Commit every 5 min so TensorBoard / --mode status stay fresh during training
    _start_periodic_commit(stop_event, interval_sec=300)
    try:
        subprocess.run(cmd, cwd=DIAMOND_DIR_POSIX, env=env, check=True)
    finally:
        stop_event.set()
        volume.commit()
        print(f"[modal] Final volume.commit() complete for {run_dir}", flush=True)

    return str(run_dir)


@app.function(
    image=diamond_image,
    cpu=2.0,
    memory=4096,
    volumes={VOL_MOUNT_POSIX: volume},
)
@modal.web_server(6006, startup_timeout=60)
def tensorboard_ui() -> None:
    """Serve live TensorBoard for all runs under /vol/runs/ (`modal serve modal_app/train_diamond.py`)."""
    runs_dir = VOL_MOUNT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    def _periodic_reload() -> None:
        stop = threading.Event()
        while not stop.wait(60):
            try:
                volume.reload()
            except Exception:
                pass

    threading.Thread(target=_periodic_reload, daemon=True).start()
    subprocess.Popen(
        [
            "tensorboard",
            "--logdir",
            str(runs_dir),
            "--host",
            "0.0.0.0",
            "--port",
            "6006",
            "--reload_interval",
            "30",
        ]
    )


@app.function(
    image=rclone_image,
    cpu=4.0,
    memory=8192,
    timeout=21600,  # 6h max; rclone copy is fully resumable if re-run
    volumes={VOL_MOUNT_POSIX: volume},
)
def sync_onedrive_shard(
    shard_idx: int,
    rel_files: List[str],
    onedrive_path: str,
    raw_dir: str = "raw_hdf5",
    transfers: int = 16,
) -> int:
    """Download one shard of relative HDF5 paths from OneDrive into the Modal Volume."""
    conf_b64 = os.environ.get("RCLONE_CONF_B64", "").strip()
    if not conf_b64:
        raise RuntimeError(
            "Missing RCLONE_CONF_B64 in Modal secret 'onedrive-rclone-secret'. "
            "Run .\\scripts\\setup_onedrive_rclone.ps1 first."
        )

    conf_path = Path(f"/tmp/rclone_shard_{shard_idx}.conf")
    conf_path.write_bytes(base64.b64decode(conf_b64))
    os.chmod(conf_path, 0o600)

    files_from = Path(f"/tmp/files_from_{shard_idx}.txt")
    files_from.write_text("\n".join(rel_files) + "\n", encoding="utf-8")

    dst_path = VOL_MOUNT / "data" / raw_dir
    dst_path.mkdir(parents=True, exist_ok=True)

    cmd = [
        "rclone",
        "copy",
        onedrive_path,
        str(dst_path),
        "--config",
        str(conf_path),
        "--files-from",
        str(files_from),
        "--transfers",
        str(transfers),
        "--checkers",
        "16",
        "--multi-thread-streams",
        "4",
        "--multi-thread-cutoff",
        "16M",
        "--buffer-size",
        "32M",
        "--retries",
        "10",
        "--low-level-retries",
        "20",
        "--stats",
        "30s",
        "--stats-one-line",
        "-v",
    ]
    print(f"[modal][shard {shard_idx}] Downloading {len(rel_files)} files -> {dst_path}", flush=True)

    stop_event = threading.Event()
    _start_periodic_commit(stop_event, interval_sec=180)
    try:
        subprocess.run(cmd, check=True)
    finally:
        stop_event.set()
        conf_path.unlink(missing_ok=True)
        files_from.unlink(missing_ok=True)
        volume.commit()

    print(f"[modal][shard {shard_idx}] Finished {len(rel_files)} files.", flush=True)
    return len(rel_files)


@app.function(
    image=rclone_image,
    cpu=4.0,
    memory=8192,
    timeout=21600,  # 6h max; rclone copy is fully resumable if re-run
    volumes={VOL_MOUNT_POSIX: volume},
)
def sync_onedrive_remote(
    onedrive_path: str = "onedrive:trackmania_world_model/data/raw_hdf5",
    raw_dir: str = "raw_hdf5",
    transfers: int = 16,
    num_shards: int = 6,
) -> int:
    """Pull raw HDF5 episodes directly from OneDrive -> Modal Volume in parallel shards.

    Lists all remote `.hdf5` files, skips any non-empty files already on the volume,
    and fans out remaining files across `num_shards` Modal containers.
    """
    conf_b64 = os.environ.get("RCLONE_CONF_B64", "").strip()
    if not conf_b64:
        raise RuntimeError(
            "Missing RCLONE_CONF_B64 in Modal secret 'onedrive-rclone-secret'. "
            "Run .\\scripts\\setup_onedrive_rclone.ps1 first."
        )

    conf_path = Path("/tmp/rclone.conf")
    conf_path.write_bytes(base64.b64decode(conf_b64))
    os.chmod(conf_path, 0o600)

    try:
        lsf_cmd = [
            "rclone",
            "lsf",
            onedrive_path,
            "--config",
            str(conf_path),
            "--files-only",
            "-R",
            "--include",
            "*.hdf5",
        ]
        res = subprocess.run(lsf_cmd, capture_output=True, text=True, check=True)
        all_files = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    finally:
        conf_path.unlink(missing_ok=True)

    volume.reload()
    dst_path = VOL_MOUNT / "data" / raw_dir
    dst_path.mkdir(parents=True, exist_ok=True)

    remaining: List[str] = []
    for rel in all_files:
        local_file = dst_path / rel
        if local_file.exists() and local_file.stat().st_size > 0:
            continue
        remaining.append(rel)

    print(
        f"[modal] OneDrive files: {len(all_files)} total | "
        f"{len(all_files) - len(remaining)} already on volume | {len(remaining)} remaining",
        flush=True,
    )

    if remaining:
        k = max(1, min(num_shards, len(remaining)))
        shards: List[List[str]] = [remaining[i::k] for i in range(k)]
        args = [(idx, shard, onedrive_path, raw_dir, transfers) for idx, shard in enumerate(shards)]
        shard_fn = sync_onedrive_shard.with_options(
            secrets=[modal.Secret.from_name("onedrive-rclone-secret")]
        )
        list(shard_fn.starmap(args))
        volume.reload()

    n_raw = sum(1 for _ in dst_path.rglob("*.hdf5"))
    print(f"[modal] OneDrive sync complete. Total HDF5 episodes in {dst_path}: {n_raw}", flush=True)
    return n_raw


@app.function(
    image=diamond_image,
    cpu=8.0,
    memory=32768,
    timeout=14400,  # 4h generous budget for 2,201 episodes
    volumes={VOL_MOUNT_POSIX: volume},
)
def build_dataset_remote(
    raw_dir: str = "raw_hdf5",
    dataset_name: str = "diamond_trackmania",
    test_fraction: float = 0.10,
    min_finishes: int = 0,
    policies: str = "",
) -> str:
    """Cheap CPU-only remote conversion from uploaded raw HDF5s -> DIAMOND full_res + low_res.

    Uses `--link-mode symlink` so `/vol/data/raw_hdf5` is never modified or duplicated.
    """
    volume.reload()
    src_path = VOL_MOUNT / "data" / raw_dir
    out_path = VOL_MOUNT / "data" / dataset_name
    if not src_path.exists():
        raise FileNotFoundError(
            f"Raw HDF5 directory not found at {src_path}. "
            f"Upload with: modal volume put {VOLUME_NAME} data/{raw_dir} /data/{raw_dir}"
        )

    cmd = [
        "python",
        "-m",
        "src.build_diamond_dataset",
        "--input-dir",
        str(src_path),
        "--out-dir",
        str(out_path),
        "--test-fraction",
        str(test_fraction),
        "--link-mode",
        "symlink",
        "--min-finishes",
        str(min_finishes),
    ]
    if policies.strip():
        cmd.extend(["--policies", policies.strip()])
    print(f"[modal] Running remote dataset builder (zero-copy symlinks): {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/opt/tm_wm", check=True)
    volume.commit()
    return str(out_path)


@app.function(
    image=diamond_image,
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={VOL_MOUNT_POSIX: volume},
)
def verify_dataset_remote(dataset_name: str = "diamond_trackmania") -> None:
    """Validate formatted DIAMOND dataset on the Modal Volume before spending GPU time."""
    volume.reload()
    dataset_root = VOL_MOUNT / "data" / dataset_name
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset directory not found at {dataset_root}")

    cmd = [
        "python",
        "-m",
        "src.verify_dataset",
        "--dataset-dir",
        str(dataset_root),
    ]
    print(f"[modal] Verifying dataset: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/opt/tm_wm", check=True)


@app.function(
    image=diamond_image,
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=1800,
    volumes={VOL_MOUNT_POSIX: volume},
)
def eval_curve_remote(
    run_name: str = "a01_proto",
    dataset_name: str = "diamond_trackmania",
    preset: str = "proto",
    num_batches: int = 32,
    script_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate all saved agent_epoch_*.pt checkpoints and render a rollout demo on 1x L4."""
    volume.reload()
    versions_dir = VOL_MOUNT / "runs" / run_name / "checkpoints" / "agent_versions"
    if not versions_dir.exists():
        raise FileNotFoundError(f"Checkpoint versions dir not found: {versions_dir}")

    ckpts = sorted(versions_dir.glob("agent_epoch_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No agent_epoch_*.pt files found in {versions_dir}")

    dataset_root = VOL_MOUNT / "data" / dataset_name
    low_res_dir = dataset_root / "low_res"
    full_res_dir = dataset_root / "full_res"
    run_out_dir = VOL_MOUNT / "runs" / run_name
    out_jsonl = run_out_dir / "eval_curve.jsonl"
    out_demo_png = run_out_dir / "demo_rollout.png"
    out_demo_mp4 = run_out_dir / "demo_rollout.mp4"
    out_summary_json = run_out_dir / "eval_summary.json"

    eval_script = r"""
import inspect, json, math, os, pathlib, re, shutil, subprocess, sys
import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval)

sys.path.insert(0, "/opt/diamond/src")
from data.batch import Batch
from models.diffusion import DiffusionSampler
from trainer import Trainer

run_name, low_res_dir, full_res_dir, preset, num_batches, out_jsonl, out_demo_png, out_demo_mp4, out_summary_json = sys.argv[1:]
num_batches = int(num_batches)
device = torch.device("cuda:0")

eval_root = pathlib.Path("/tmp/eval_run")
shutil.rmtree(eval_root, ignore_errors=True)
eval_root.mkdir(parents=True, exist_ok=True)
os.chdir(eval_root)

with initialize_config_dir(version_base="1.1", config_dir="/opt/diamond/config"):
    cfg = compose(
        config_name="trainer",
        overrides=[
            "env=trackmania",
            f"agent=trackmania_{preset}",
            f"env.path_data_low_res={low_res_dir}",
            f"env.path_data_full_res={full_res_dir}",
            "common.devices=0",
            "common.resume=False",
            "training.compile_wm=False",
            "wandb.mode=disabled",
        ],
    )

trainer_cfg_dir = eval_root / ".hydra"
trainer_cfg_dir.mkdir(parents=True, exist_ok=True)
OmegaConf.save(cfg, trainer_cfg_dir / "config.yaml")

trainer = Trainer(cfg, pathlib.Path("/opt/diamond"))
agent = trainer.agent.to(device).eval()

low_test_dir = pathlib.Path(low_res_dir) / "test"
test_pts = sorted(p for p in low_test_dir.rglob("*.pt") if p.name != "info.pt")
if not test_pts:
    raise FileNotFoundError(f"No test .pt episodes found under {low_test_dir}")

rng = np.random.default_rng(0)
chosen_pts = [test_pts[i] for i in rng.choice(len(test_pts), size=min(len(test_pts), 64), replace=False)]
episodes = []
for p in chosen_pts:
    ep = torch.load(p, map_location="cpu", weights_only=False)
    h5_path = pathlib.Path(full_res_dir) / ep["info"]["original_file_id"]
    if h5_path.exists():
        episodes.append((ep, h5_path))
    if len(episodes) >= 24:
        break

if not episodes:
    raise FileNotFoundError("Could not pair any test .pt episodes with full_res HDF5 files.")

batch_params = set(inspect.signature(Batch).parameters.keys())

def make_batch(obs_list, act_list, info_list=None):
    obs_t = torch.stack(obs_list, dim=0).to(device)
    act_t = torch.stack(act_list, dim=0).to(device)
    bs, seq_len = obs_t.shape[:2]
    kwargs = {
        "obs": obs_t,
        "act": act_t,
        "rew": torch.zeros(bs, seq_len, dtype=torch.float32, device=device),
        "end": torch.zeros(bs, seq_len, dtype=torch.uint8, device=device),
        "trunc": torch.zeros(bs, seq_len, dtype=torch.uint8, device=device),
        "mask_padding": torch.ones(bs, seq_len, dtype=torch.bool, device=device),
        "info": info_list if info_list is not None else [{} for _ in range(bs)],
        "segment_ids": [None for _ in range(bs)],
    }
    return Batch(**{k: v for k, v in kwargs.items() if k in batch_params})

den_seq = int(cfg.agent.denoiser.inner_model.num_steps_conditioning) + 1
up_seq = int(cfg.agent.upsampler.inner_model.num_steps_conditioning) + 1
upsampling_factor = int(cfg.agent.upsampler.upsampling_factor)

den_batches = []
for b_idx in range(num_batches):
    obs_l, act_l = [], []
    for _ in range(16):
        ep, _ = episodes[int(rng.integers(len(episodes)))]
        t_max = ep["obs"].shape[0]
        s = int(rng.integers(0, max(1, t_max - den_seq)))
        obs_f = ep["obs"][s : s + den_seq].float().div(127.5).sub(1.0)
        act_f = ep["act"][s : s + den_seq].float()
        obs_l.append(obs_f)
        act_l.append(act_f)
    den_batches.append(make_batch(obs_l, act_l))

up_batches = []
for b_idx in range(min(num_batches, 24)):
    obs_l, act_l, info_l = [], [], []
    for _ in range(8):
        ep, h5_path = episodes[int(rng.integers(len(episodes)))]
        t_max = ep["obs"].shape[0]
        s = int(rng.integers(0, max(1, t_max - up_seq)))
        frames = []
        with h5py.File(h5_path, "r") as hf:
            for ti in range(s, s + up_seq):
                bgr = hf[f"frame_{ti}_x"][:]
                rgb = bgr[:, :, ::-1].copy()
                frames.append(torch.from_numpy(rgb).permute(2, 0, 1))
        obs_f = ep["obs"][s : s + up_seq].float().div(127.5).sub(1.0)
        full_f = torch.stack(frames, dim=0).float().div(127.5).sub(1.0).to(device)
        act_f = ep["act"][s : s + up_seq].float()
        obs_l.append(obs_f)
        act_l.append(act_f)
        info_l.append({"full_res": full_f})
    up_batches.append(make_batch(obs_l, act_l, info_list=info_l))

ckpts = sorted(pathlib.Path(f"/vol/runs/{run_name}/checkpoints/agent_versions").glob("agent_epoch_*.pt"))
records = []
latest_ckpt = ckpts[-1]
for p in ckpts:
    m = re.search(r"(\d+)", p.stem)
    epoch = int(m.group(1)) if m else 0
    sd = torch.load(p, map_location=device, weights_only=False)
    agent.load_state_dict(sd, strict=False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        den_losses = [float(agent.denoiser(b)[0].item()) for b in den_batches]
        up_losses = [float(agent.upsampler(b)[0].item()) for b in up_batches]
    rec = {
        "step": epoch,
        "metrics": {
            "denoiser/val_loss": sum(den_losses) / max(1, len(den_losses)),
            "upsampler/val_loss": sum(up_losses) / max(1, len(up_losses)),
        },
    }
    records.append(rec)
    print(
        f"[eval-curve] epoch={epoch:03d} | denoiser_val={rec['metrics']['denoiser/val_loss']:.5f} | "
        f"upsampler_val={rec['metrics']['upsampler/val_loss']:.5f}",
        flush=True,
    )

pathlib.Path(out_jsonl).write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

# Render autoregressive rollout demo using the latest checkpoint
sd = torch.load(latest_ckpt, map_location=device, weights_only=False)
agent.load_state_dict(sd, strict=False)
latest_m = re.search(r"(\d+)", latest_ckpt.stem)
latest_epoch = int(latest_m.group(1)) if latest_m else 0

ctx_len = int(cfg.agent.denoiser.inner_model.num_steps_conditioning)
up_ctx_len = int(cfg.agent.upsampler.inner_model.num_steps_conditioning)
rollout_steps = 24

# Pick a clean, nominal-physics, non-crashing active driving clip from the held-out test split
best_strict = None
best_strict_score = -1.0
best_relaxed = None
best_relaxed_score = -1.0

for ep, h5_path in episodes:
    t_max = ep["obs"].shape[0]
    if t_max < ctx_len + rollout_steps + 30:
        continue
    with h5py.File(h5_path, "r") as hf:
        num_finishes = int(hf.attrs.get("num_finishes", 0))
        policy_name = str(hf.attrs.get("policy_name", ""))
        has_state = "frame_0_state" in hf
        bonus = 2.0 if (num_finishes >= 1 or "replay" in policy_name.lower()) else 1.0
        max_cand = min(t_max - ctx_len - rollout_steps, 260)
        for cand_t in range(30, max_cand, 15):
            w_act_all = ep["act"][cand_t : cand_t + ctx_len + rollout_steps]
            if (w_act_all[:, 4] - 1.0).abs().max().item() >= 0.05 or (w_act_all[:, 5] - 1.0).abs().max().item() >= 0.05:
                continue
            w_act = ep["act"][cand_t + ctx_len : cand_t + ctx_len + rollout_steps]
            gas_frac = float((w_act[:, 0] > 0.5).float().mean().item())
            brake_frac = float((w_act[:, 1] > 0.5).float().mean().item())
            steer_frac = float(((w_act[:, 2] > 0.5) | (w_act[:, 3] > 0.5)).float().mean().item())

            w_obs = ep["obs"][cand_t + ctx_len : cand_t + ctx_len + rollout_steps].float()
            frame_diffs = (w_obs[1:] - w_obs[:-1]).abs().mean(dim=(1, 2, 3))
            mean_diff = float(frame_diffs.mean().item())
            max_diff = float(frame_diffs.max().item())

            if gas_frac >= 0.70 and mean_diff >= 3.0 and max_diff <= 35.0:
                rel_score = bonus * mean_diff * (0.5 + steer_frac)
                if rel_score > best_relaxed_score:
                    best_relaxed_score = rel_score
                    best_relaxed = (ep, h5_path, policy_name, num_finishes, cand_t, mean_diff, max_diff, gas_frac, steer_frac)

            if not (gas_frac >= 0.85 and brake_frac <= 0.10 and 4.0 <= mean_diff <= 22.0 and max_diff <= 30.0):
                continue

            if has_state:
                speeds = [float(hf[f"frame_{ti}_state"][0]) for ti in range(cand_t + ctx_len, cand_t + ctx_len + rollout_steps)]
                if min(speeds) < 15.0 or max(speeds) > 130.0 or (speeds[-1] < speeds[0] - 10.0):
                    continue

            strict_score = bonus * mean_diff * (0.5 + steer_frac)
            if strict_score > best_strict_score:
                best_strict_score = strict_score
                best_strict = (ep, h5_path, policy_name, num_finishes, cand_t, mean_diff, max_diff, gas_frac, steer_frac)

chosen = best_strict if best_strict is not None else best_relaxed
if chosen is not None:
    demo_ep, demo_h5, pol_name, n_fin, start_t, m_diff, mx_diff, g_frac, st_frac = chosen
    tier = "strict" if best_strict is not None else "relaxed"
    print(
        f"[eval-curve] Selected {tier} driving clip: {demo_h5.name} (policy={pol_name!r}, finishes={n_fin}) "
        f"start_t={start_t} (mean_diff={m_diff:.2f}, max_diff={mx_diff:.2f}, gas={g_frac:.2f}, steer={st_frac:.2f})",
        flush=True,
    )
else:
    demo_ep, demo_h5 = episodes[0]
    start_t = min(120, max(0, demo_ep["obs"].shape[0] - ctx_len - rollout_steps))
    print(f"[eval-curve] Fallback clip: {demo_h5.name} start_t={start_t}", flush=True)

gt_low_all = demo_ep["obs"][start_t : start_t + ctx_len + rollout_steps].float().div(127.5).sub(1.0).to(device)
act_all = demo_ep["act"][start_t : start_t + ctx_len + rollout_steps].float().to(device)

gt_full_list = []
with h5py.File(demo_h5, "r") as hf:
    for ti in range(start_t, start_t + ctx_len + rollout_steps):
        bgr = hf[f"frame_{ti}_x"][:]
        gt_full_list.append(bgr[:, :, ::-1].copy())

gt_full_frames = gt_full_list[ctx_len : ctx_len + rollout_steps]
pred_full_frames = []
psnrs = []


def make_sampler(sampler_cfg, denoiser_mod):
    try:
        obj = instantiate(sampler_cfg, denoiser=denoiser_mod)
        if hasattr(obj, "sample"):
            return obj
    except Exception:
        pass
    return DiffusionSampler(denoiser_mod, instantiate(sampler_cfg))


sampler_den = make_sampler(cfg.world_model_env.diffusion_sampler_next_obs, agent.denoiser)
sampler_up = None
if getattr(agent, "upsampler", None) is not None and hasattr(cfg.world_model_env, "diffusion_sampler_upsampling"):
    sampler_up = make_sampler(cfg.world_model_env.diffusion_sampler_upsampling, agent.upsampler)
assert sampler_up is not None, "Expected trained upsampler to be instantiated"

obs_buf = gt_low_all[:ctx_len].unsqueeze(0).clone()
act_buf = act_all[:ctx_len].unsqueeze(0).clone()
obs_full_buf = torch.stack(
    [
        torch.from_numpy(gt_full_list[i]).permute(2, 0, 1).float().div(127.5).sub(1.0)
        for i in range(ctx_len - up_ctx_len, ctx_len)
    ],
    dim=0,
).unsqueeze(0).to(device)

with torch.no_grad():
    for step_i in range(rollout_steps):
        next_low, _ = sampler_den.sample(obs_buf, act_buf)
        next_low_frame = next_low[:, -1] if next_low.ndim == 5 else next_low

        low_res_up = torch.nn.functional.interpolate(
            next_low_frame, scale_factor=upsampling_factor, mode="bicubic"
        ).unsqueeze(1)
        up_cond_obs = torch.cat((obs_full_buf, low_res_up), dim=1)
        up_out, _ = sampler_up.sample(up_cond_obs, None)
        pred_f = up_out[:, -1] if up_out.ndim == 5 else up_out
        if step_i == 0:
            print(f"[eval-curve] Upsampler active: pred_f shape={tuple(pred_f.shape)}", flush=True)

        pred_rgb = ((pred_f[0].clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        gt_rgb = gt_full_frames[step_i]
        mse = float(np.mean((pred_rgb.astype(np.float32) - gt_rgb.astype(np.float32)) ** 2))
        psnr = 20.0 * math.log10(255.0 / math.sqrt(max(mse, 1e-8)))
        psnrs.append(psnr)
        pred_full_frames.append(pred_rgb)

        next_act = act_all[ctx_len + step_i].view(1, 1, -1)
        obs_buf = torch.cat([obs_buf[:, 1:], next_low_frame.unsqueeze(1)], dim=1)
        act_buf = torch.cat([act_buf[:, 1:], next_act], dim=1)
        obs_full_buf = torch.cat([obs_full_buf[:, 1:], pred_f.unsqueeze(1)], dim=1)

mean_psnr = sum(psnrs) / max(1, len(psnrs))
print(f"[eval-curve] 24-step autoregressive rollout mean PSNR: {mean_psnr:.2f} dB", flush=True)

# Build 8-frame side-by-side contact sheet PNG
sample_idxs = np.linspace(0, rollout_steps - 1, 8, dtype=int)
h, w = gt_full_frames[0].shape[:2]
pad = 8
header_h = 34
canvas = Image.new("RGB", (w * 2 + pad * 3, len(sample_idxs) * (h + pad) + header_h + pad), (20, 22, 26))
draw = ImageDraw.Draw(canvas)
draw.text((pad, 10), f"Ground Truth (A01-Race Held-Out Test)", fill=(220, 230, 240))
draw.text((w + pad * 2, 10), f"DIAMOND Rollout ({latest_ckpt.stem}, PSNR={mean_psnr:.2f} dB)", fill=(130, 230, 170))
for row_i, idx in enumerate(sample_idxs):
    y = header_h + row_i * (h + pad)
    canvas.paste(Image.fromarray(gt_full_frames[idx]), (pad, y))
    canvas.paste(Image.fromarray(pred_full_frames[idx]), (w + pad * 2, y))
    draw.text((pad + 4, y + 4), f"t+{idx+1} ({(idx+1)*0.06:.2f}s)", fill=(255, 255, 180))
    draw.text((w + pad * 2 + 4, y + 4), f"PSNR {psnrs[idx]:.1f} dB", fill=(180, 255, 200))
canvas.save(out_demo_png)

# Save side-by-side MP4 video
raw_mp4 = "/tmp/raw_demo.mp4"
vw = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 16.67, (w * 2 + pad, h + header_h))
for i in range(rollout_steps):
    frame = np.full((h + header_h, w * 2 + pad, 3), 20, dtype=np.uint8)
    frame[header_h:, :w] = gt_full_frames[i][:, :, ::-1]
    frame[header_h:, w + pad :] = pred_full_frames[i][:, :, ::-1]
    cv2.putText(frame, f"Ground Truth  t+{i+1}/24", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.putText(frame, f"DIAMOND Ep{latest_epoch}  PSNR {psnrs[i]:.1f} dB", (w + pad + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 240, 160), 1)
    vw.write(frame)
vw.release()
subprocess.run(["ffmpeg", "-y", "-i", raw_mp4, "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(out_demo_mp4)], check=False)
if not pathlib.Path(out_demo_mp4).exists():
    shutil.copy2(raw_mp4, out_demo_mp4)

pathlib.Path(out_summary_json).write_text(
    json.dumps(
        {
            "rollout_psnr": mean_psnr,
            "psnrs": psnrs,
            "latest_ckpt": latest_ckpt.name,
            "latest_epoch": latest_epoch,
        }
    ),
    encoding="utf-8",
)
"""
    script_path = Path("/tmp/eval_curve_runner.py")
    script_body = script_override if (script_override and script_override.strip()) else eval_script
    script_path.write_text(script_body, encoding="utf-8")
    try:
        proc = subprocess.run(
            [
                "python",
                str(script_path),
                run_name,
                str(low_res_dir),
                str(full_res_dir),
                preset,
                str(num_batches),
                str(out_jsonl),
                str(out_demo_png),
                str(out_demo_mp4),
                str(out_summary_json),
            ],
            cwd=DIAMOND_DIR_POSIX,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if proc.stdout:
            print(proc.stdout, flush=True)
        if proc.returncode != 0:
            tail = (proc.stdout or "")[-12000:]
            raise RuntimeError(f"eval_curve_runner failed (exit {proc.returncode}):\n{tail}")
    finally:
        script_path.unlink(missing_ok=True)

    volume.commit()
    records = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads(out_summary_json.read_text(encoding="utf-8"))
    return {
        "records": records,
        "rollout_psnr": summary["rollout_psnr"],
        "latest_ckpt": summary.get("latest_ckpt"),
        "latest_epoch": summary.get("latest_epoch"),
        "demo_png_b64": base64.b64encode(out_demo_png.read_bytes()).decode("ascii"),
        "demo_mp4_b64": base64.b64encode(out_demo_mp4.read_bytes()).decode("ascii"),
    }


@app.function(
    image=diamond_image,
    cpu=2.0,
    memory=4096,
    timeout=300,
    volumes={VOL_MOUNT_POSIX: volume},
)
def check_status(
    run_name: str = "a01_proto",
    dataset_name: str = "diamond_trackmania",
    raw_dir: str = "raw_hdf5",
) -> None:
    """Inspect uploaded raw HDF5s, formatted dataset, checkpoints, and latest training metrics."""
    volume.reload()
    raw_root = VOL_MOUNT / "data" / raw_dir
    dataset_root = VOL_MOUNT / "data" / dataset_name
    run_dir = VOL_MOUNT / "runs" / run_name

    print(f"=== Volume: {VOLUME_NAME} ===")
    print(f"Raw HDF5 dir ({raw_root}): {'EXISTS' if raw_root.exists() else 'MISSING'}")
    if raw_root.exists():
        n_raw = sum(1 for _ in raw_root.rglob("*.hdf5"))
        print(f"  raw HDF5 episodes: {n_raw}")

    print(f"\nDataset dir ({dataset_root}): {'EXISTS' if dataset_root.exists() else 'MISSING'}")
    if (dataset_root / "full_res").exists():
        n_hdf5 = sum(1 for _ in (dataset_root / "full_res").rglob("*.hdf5"))
        print(f"  full_res HDF5 episodes: {n_hdf5}")
    for split in ("train", "test"):
        info_pt = dataset_root / "low_res" / split / "info.pt"
        print(f"  low_res/{split}/info.pt: {'OK' if info_pt.exists() else 'MISSING'}")

    print(f"\nRun dir ({run_dir}): {'EXISTS' if run_dir.exists() else 'MISSING'}")
    ckpt_dir = run_dir / "checkpoints"
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.iterdir()):
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"  checkpoint: {p.name} ({size_mb:.1f} MB)")

    samples_dir = run_dir / "samples"
    if samples_dir.exists():
        n_samples = sum(1 for _ in samples_dir.glob("*.png"))
        print(f"  logged sample PNGs: {n_samples}")

    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        lines = metrics_path.read_text(encoding="utf-8").splitlines()
        print(f"  metrics.jsonl entries: {len(lines)}")
        if lines:
            print("  latest metrics:")
            for line in lines[-5:]:
                rec = json.loads(line)
                m_str = ", ".join(f"{k}={v:.4g}" for k, v in list(rec.get("metrics", {}).items())[:6])
                print(f"    step={rec.get('step')} ({rec.get('elapsed_s')}s): {m_str}")


def _validate_vol_segment(value: str, field_name: str) -> str:
    """Ensure volume path segment is non-empty and free of path traversal."""
    cleaned = value.strip()
    if not cleaned or cleaned in (".", "..") or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return cleaned


def _collect_status(
    run_name: str = "a01_proto",
    dataset_name: str = "diamond_trackmania",
    raw_dir: str = "raw_hdf5",
) -> Dict[str, Any]:
    """Collect JSON-serializable Modal Volume counts, checkpoints, metrics, and artifacts."""
    run_name = _validate_vol_segment(run_name, "run_name")
    dataset_name = _validate_vol_segment(dataset_name, "dataset_name")
    raw_dir = _validate_vol_segment(raw_dir, "raw_dir")

    raw_root = VOL_MOUNT / "data" / raw_dir
    dataset_root = VOL_MOUNT / "data" / dataset_name
    runs_root = VOL_MOUNT / "runs"
    run_dir = runs_root / run_name

    raw_exists = raw_root.exists()
    raw_hdf5_count = sum(1 for _ in raw_root.rglob("*.hdf5")) if raw_exists else 0

    dataset_exists = dataset_root.exists()
    full_res_dir = dataset_root / "full_res"
    full_res_hdf5_count = sum(1 for _ in full_res_dir.rglob("*.hdf5")) if full_res_dir.exists() else 0
    low_res_splits = {
        split: (dataset_root / "low_res" / split / "info.pt").exists()
        for split in ("train", "test")
    }

    runs = sorted(p.name for p in runs_root.iterdir() if p.is_dir()) if runs_root.exists() else []
    run_exists = run_dir.exists()

    checkpoints: List[Dict[str, Any]] = []
    ckpt_dir = run_dir / "checkpoints"
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.iterdir()):
            size_mb = 0.0 if p.is_dir() else round(p.stat().st_size / (1024 * 1024), 2)
            checkpoints.append({"name": p.name, "is_dir": p.is_dir(), "size_mb": size_mb})

    agent_versions: List[Dict[str, Any]] = []
    versions_dir = ckpt_dir / "agent_versions"
    if versions_dir.exists():
        for p in sorted(versions_dir.glob("agent_epoch_*.pt")):
            agent_versions.append({"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)})

    samples_dir = run_dir / "samples"
    logged_sample_pngs = sum(1 for _ in samples_dir.glob("*.png")) if samples_dir.exists() else 0

    metrics_path = run_dir / "metrics.jsonl"
    metrics_entries = 0
    latest_metrics: List[Dict[str, Any]] = []
    if metrics_path.exists():
        lines = [line.strip() for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        metrics_entries = len(lines)
        for line in lines[-5:]:
            try:
                latest_metrics.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    artifacts: Dict[str, Dict[str, Any]] = {}
    for fname in ("eval_curve.jsonl", "demo_rollout.png", "demo_rollout.mp4", "eval_summary.json"):
        fpath = run_dir / fname
        artifacts[fname] = {
            "exists": fpath.exists(),
            "size_bytes": fpath.stat().st_size if fpath.exists() else 0,
        }

    return {
        "volume": VOLUME_NAME,
        "raw_dir": str(raw_root),
        "raw_exists": raw_exists,
        "raw_hdf5_count": raw_hdf5_count,
        "dataset_dir": str(dataset_root),
        "dataset_exists": dataset_exists,
        "full_res_hdf5_count": full_res_hdf5_count,
        "low_res_splits": low_res_splits,
        "runs": runs,
        "run_name": run_name,
        "run_dir": str(run_dir),
        "run_exists": run_exists,
        "checkpoints": checkpoints,
        "agent_versions": agent_versions,
        "logged_sample_pngs": logged_sample_pngs,
        "metrics_entries": metrics_entries,
        "latest_metrics": latest_metrics,
        "artifacts": artifacts,
    }


@app.function(
    image=web_image,
    cpu=2.0,
    memory=2048,
    timeout=1800,
    volumes={VOL_MOUNT_POSIX: volume},
    secrets=[modal.Secret.from_name(CONTROL_SECRET_NAME)],
)
@modal.fastapi_endpoint(method="POST")
async def control_api(request: Request) -> JSONResponse:
    """Authenticated HTTPS JSON control endpoint for status, eval-curve, poll, fetch-artifacts, and train."""
    expected = os.environ.get("CONTROL_API_TOKEN", "").strip()
    if not expected:
        return JSONResponse(
            {"ok": False, "error": f"Server misconfigured: missing CONTROL_API_TOKEN in secret {CONTROL_SECRET_NAME!r}"},
            status_code=500,
        )

    auth_header = request.headers.get("authorization", "").strip()
    parts = auth_header.split(None, 1)
    provided = parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else ""
    if not provided or not hmac.compare_digest(provided, expected):
        return JSONResponse({"ok": False, "error": "Unauthorized"}, status_code=401)

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object"}, status_code=400)

    action = str(payload.get("action", "")).strip()
    try:
        if action == "status":
            await volume.reload.aio()
            status_data = _collect_status(
                run_name=str(payload.get("run_name", "a01_proto")),
                dataset_name=str(payload.get("dataset_name", "diamond_trackmania")),
                raw_dir=str(payload.get("raw_dir", "raw_hdf5")),
            )
            return JSONResponse({"ok": True, **status_data})

        if action == "eval-curve":
            run_name = _validate_vol_segment(str(payload.get("run_name", "a01_proto")), "run_name")
            dataset_name = _validate_vol_segment(str(payload.get("dataset_name", "diamond_trackmania")), "dataset_name")
            preset = str(payload.get("preset", "proto"))
            num_batches = int(payload.get("num_batches", 32))
            script_override = payload.get("script_override")
            is_async = bool(payload.get("async", False))
            if is_async:
                call = await eval_curve_remote.spawn.aio(
                    run_name=run_name,
                    dataset_name=dataset_name,
                    preset=preset,
                    num_batches=num_batches,
                    script_override=script_override,
                )
                return JSONResponse({"ok": True, "status": "running", "call_id": call.object_id})
            res = await eval_curve_remote.remote.aio(
                run_name=run_name,
                dataset_name=dataset_name,
                preset=preset,
                num_batches=num_batches,
                script_override=script_override,
            )
            return JSONResponse({"ok": True, "status": "completed", **res})

        if action == "poll":
            call_id = str(payload.get("call_id", "")).strip()
            if not call_id:
                return JSONResponse({"ok": False, "error": "Missing call_id"}, status_code=400)
            call = modal.FunctionCall.from_id(call_id)
            try:
                res = await call.get.aio(timeout=0)
            except TimeoutError:
                return JSONResponse({"ok": True, "status": "running", "call_id": call_id})
            return JSONResponse({"ok": True, "status": "completed", "call_id": call_id, "result": res})

        if action == "fetch-artifacts":
            run_name = _validate_vol_segment(str(payload.get("run_name", "a01_proto")), "run_name")
            await volume.reload.aio()
            run_dir = VOL_MOUNT / "runs" / run_name
            out_jsonl = run_dir / "eval_curve.jsonl"
            out_demo_png = run_dir / "demo_rollout.png"
            out_demo_mp4 = run_dir / "demo_rollout.mp4"
            out_summary_json = run_dir / "eval_summary.json"

            missing: List[str] = []
            records: List[Dict[str, Any]] = []
            if out_jsonl.exists():
                records = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            else:
                missing.append("eval_curve.jsonl")

            summary: Dict[str, Any] = {}
            if out_summary_json.exists():
                summary = json.loads(out_summary_json.read_text(encoding="utf-8"))
            else:
                missing.append("eval_summary.json")

            demo_png_b64 = ""
            if out_demo_png.exists():
                demo_png_b64 = base64.b64encode(out_demo_png.read_bytes()).decode("ascii")
            else:
                missing.append("demo_rollout.png")

            demo_mp4_b64 = ""
            if out_demo_mp4.exists():
                demo_mp4_b64 = base64.b64encode(out_demo_mp4.read_bytes()).decode("ascii")
            else:
                missing.append("demo_rollout.mp4")

            return JSONResponse(
                {
                    "ok": True,
                    "run_name": run_name,
                    "records": records,
                    "rollout_psnr": summary.get("rollout_psnr"),
                    "latest_ckpt": summary.get("latest_ckpt"),
                    "latest_epoch": summary.get("latest_epoch"),
                    "demo_png_b64": demo_png_b64,
                    "demo_mp4_b64": demo_mp4_b64,
                    "missing": missing,
                }
            )

        if action == "train":
            gpu = str(payload.get("gpu", "H100:2"))
            if gpu not in GPU_PRESETS:
                return JSONResponse(
                    {"ok": False, "error": f"Unknown gpu {gpu!r}. Supported: {sorted(GPU_PRESETS.keys())}"},
                    status_code=400,
                )
            run_name = _validate_vol_segment(str(payload.get("run_name", "a01_proto")), "run_name")
            dataset_name = _validate_vol_segment(str(payload.get("dataset_name", "diamond_trackmania")), "dataset_name")
            preset = str(payload.get("preset", "proto"))
            epochs = int(payload.get("epochs", 300))
            cfg = GPU_PRESETS[gpu]
            bs_den = int(payload.get("batch_size_denoiser", 0)) or int(cfg["batch_size_denoiser"])
            bs_up = int(payload.get("batch_size_upsampler", 0)) or int(cfg["batch_size_upsampler"])
            ga = int(payload.get("grad_acc_steps", 0)) or int(cfg["grad_acc_steps"])
            nw = int(payload.get("num_workers", 0)) or int(cfg["num_workers"])
            compile_wm = bool(payload.get("compile_wm", False))
            resume = bool(payload.get("resume", not bool(payload.get("no_resume", False))))
            extra_args = str(payload.get("extra_args", ""))

            runner = train_diamond.with_options(
                gpu=cfg["gpu"],
                cpu=cfg["cpu"],
                memory=cfg["memory"],
            )
            call = await runner.spawn.aio(
                run_name=run_name,
                dataset_name=dataset_name,
                preset=preset,
                epochs=epochs,
                batch_size_denoiser=bs_den,
                batch_size_upsampler=bs_up,
                grad_acc_steps=ga,
                num_workers=nw,
                compile_wm=compile_wm,
                resume=resume,
                extra_args=extra_args,
            )
            return JSONResponse(
                {
                    "ok": True,
                    "status": "spawned",
                    "call_id": call.object_id,
                    "config": {
                        "gpu": cfg["gpu"],
                        "cpu": cfg["cpu"],
                        "memory": cfg["memory"],
                        "batch_size_denoiser": bs_den,
                        "batch_size_upsampler": bs_up,
                        "grad_acc_steps": ga,
                        "num_workers": nw,
                        "preset": preset,
                        "epochs": epochs,
                        "run_name": run_name,
                        "dataset_name": dataset_name,
                        "resume": resume,
                    },
                }
            )

        return JSONResponse(
            {
                "ok": False,
                "error": f"Unknown action {action!r}. Valid actions: ['status', 'eval-curve', 'poll', 'fetch-artifacts', 'train']",
            },
            status_code=400,
        )
    except Exception as exc:
        return JSONResponse(
            {
                "ok": False,
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
            status_code=500,
        )


@app.local_entrypoint()
def main(
    mode: str = "train",
    gpu: str = "H100:2",
    run_name: str = "a01_proto",
    dataset_name: str = "diamond_trackmania",
    raw_dir: str = "raw_hdf5",
    onedrive_path: str = "onedrive:trackmania_world_model/data/raw_hdf5",
    transfers: int = 16,
    shards: int = 6,
    min_finishes: int = 0,
    policies: str = "",
    preset: str = "proto",
    epochs: int = 300,
    batch_size_denoiser: int = 0,
    batch_size_upsampler: int = 0,
    grad_acc_steps: int = 0,
    num_workers: int = 0,
    compile_wm: bool = False,
    no_resume: bool = False,
    extra_args: str = "",
) -> None:
    if mode == "status":
        check_status.remote(run_name=run_name, dataset_name=dataset_name, raw_dir=raw_dir)
    elif mode == "sync-onedrive":
        sync_fn = sync_onedrive_remote.with_options(
            secrets=[modal.Secret.from_name("onedrive-rclone-secret")]
        )
        n = sync_fn.remote(
            onedrive_path=onedrive_path,
            raw_dir=raw_dir,
            transfers=transfers,
            num_shards=shards,
        )
        print(f"Synced {n} HDF5 episodes from OneDrive to Modal volume /data/{raw_dir}")
    elif mode == "build-dataset":
        out = build_dataset_remote.remote(
            raw_dir=raw_dir,
            dataset_name=dataset_name,
            min_finishes=min_finishes,
            policies=policies,
        )
        print(f"Built DIAMOND dataset on Modal volume at: {out}")
    elif mode == "verify":
        verify_dataset_remote.remote(dataset_name=dataset_name)
    elif mode == "eval-curve":
        res = eval_curve_remote.remote(
            run_name=run_name,
            dataset_name=dataset_name,
            preset=preset,
        )
        records = res["records"]
        out_jsonl = Path(f"eval_curve_{run_name}.jsonl")
        out_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        out_demo_png = Path(f"demo_rollout_{run_name}.png")
        out_demo_png.write_bytes(base64.b64decode(res["demo_png_b64"]))
        out_demo_mp4 = Path(f"demo_rollout_{run_name}.mp4")
        out_demo_mp4.write_bytes(base64.b64decode(res["demo_mp4_b64"]))

        print(f"\nSaved evaluation curve data to {out_jsonl}:")
        for r in records:
            m = r["metrics"]
            print(
                f"  Epoch {r['step']:3d}: denoiser/val_loss={m['denoiser/val_loss']:.5f}, "
                f"upsampler/val_loss={m['upsampler/val_loss']:.5f}"
            )
        print(f"24-step autoregressive rollout mean PSNR: {res['rollout_psnr']:.2f} dB")
        print(f"Saved rollout contact sheet: {out_demo_png}")
        print(f"Saved rollout video:         {out_demo_mp4}")

        out_png = Path(f"loss_curve_{run_name}.png")
        try:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/plot_loss.py",
                    "--input",
                    str(out_jsonl),
                    "--out",
                    str(out_png),
                    "--run-name",
                    run_name,
                    "--smooth",
                    "1",
                ],
                check=True,
            )
        except Exception as exc:
            print(f"Run locally to render PNG: python scripts/plot_loss.py --input {out_jsonl} --out {out_png} --smooth 1 ({exc})")
    elif mode == "train":
        if gpu not in GPU_PRESETS:
            raise ValueError(f"Unknown --gpu {gpu!r}. Supported: {sorted(GPU_PRESETS.keys())}")
        cfg = GPU_PRESETS[gpu]
        bs_den = batch_size_denoiser if batch_size_denoiser > 0 else int(cfg["batch_size_denoiser"])
        bs_up = batch_size_upsampler if batch_size_upsampler > 0 else int(cfg["batch_size_upsampler"])
        ga = grad_acc_steps if grad_acc_steps > 0 else int(cfg["grad_acc_steps"])
        nw = num_workers if num_workers > 0 else int(cfg["num_workers"])

        print(
            f"[modal] Config: gpu={cfg['gpu']}, cpu={cfg['cpu']}, ram={cfg['memory'] // 1024}GiB "
            f"(~${cfg['est_hourly_usd']:.2f}/hr) | bs_den={bs_den}, bs_up={bs_up}, grad_acc={ga}"
        )
        runner = train_diamond.with_options(
            gpu=cfg["gpu"],
            cpu=cfg["cpu"],
            memory=cfg["memory"],
        )
        out = runner.remote(
            run_name=run_name,
            dataset_name=dataset_name,
            preset=preset,
            epochs=epochs,
            batch_size_denoiser=bs_den,
            batch_size_upsampler=bs_up,
            grad_acc_steps=ga,
            num_workers=nw,
            compile_wm=compile_wm,
            resume=not no_resume,
            extra_args=extra_args,
        )
        print(f"Training finished. Outputs saved on Modal volume at: {out}")
    else:
        raise ValueError(f"Unknown mode {mode!r}. Use 'train', 'build-dataset', 'verify', or 'status'.")
