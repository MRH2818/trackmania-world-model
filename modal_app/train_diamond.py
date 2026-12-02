"""Modal app for training a Trackmania DIAMOND world model on 4x NVIDIA H100 GPUs.

Usage:
    # 1. Authenticate Modal once
    pip install modal
    modal setup

    # 2. Upload your formatted DIAMOND dataset to the persistent Modal Volume
    modal volume create trackmania-diamond-vol
    modal volume put trackmania-diamond-vol data/diamond_trackmania /data/diamond_trackmania

    # 3. Launch 4x H100 training (auto-resumes if checkpoints already exist)
    modal run modal_app/train_diamond.py --run-name a01_proto --preset proto --epochs 300

    # 4. Download the trained checkpoint when finished
    modal volume get trackmania-diamond-vol /runs/a01_proto/checkpoints/agent.pt ./agent.pt
"""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import threading
from typing import List, Optional

import modal

APP_NAME = "trackmania-diamond-train"
VOLUME_NAME = "trackmania-diamond-vol"
VOL_MOUNT = Path("/vol")
DIAMOND_DIR = Path("/opt/diamond")

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

diamond_image = (
    modal.Image.debian_slim(python_version="3.10")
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
        "torcheval==0.0.7",
        "tqdm==4.66.4",
        "wandb==0.17.0",
        "PyYAML>=6.0",
    )
    .run_commands(
        f"git clone --branch csgo --single-branch --depth 1 https://github.com/eloialonso/diamond.git {DIAMOND_DIR}"
    )
    .add_local_file(
        REPO_ROOT / "configs" / "diamond_trackmania.yaml",
        remote_path=f"{DIAMOND_DIR}/config/env/trackmania.yaml",
    )
    .add_local_file(
        REPO_ROOT / "configs" / "agent_trackmania_proto.yaml",
        remote_path=f"{DIAMOND_DIR}/config/agent/trackmania_proto.yaml",
    )
    .add_local_file(
        REPO_ROOT / "configs" / "agent_trackmania_full.yaml",
        remote_path=f"{DIAMOND_DIR}/config/agent/trackmania_full.yaml",
    )
    .add_local_dir(
        REPO_ROOT / "src",
        remote_path="/opt/tm_wm/src",
    )
)


def _start_periodic_commit(stop_event: threading.Event, interval_sec: int = 900) -> threading.Thread:
    """Periodically commit checkpoints to the Modal Volume so progress survives timeouts."""

    def _loop() -> None:
        while not stop_event.wait(interval_sec):
            try:
                volume.commit()
                print("[modal] Committed volume checkpoints.", flush=True)
            except Exception as exc:
                print(f"[modal] Warning: periodic volume.commit() failed: {exc}", flush=True)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


@app.function(
    image=diamond_image,
    gpu="H100:4",
    cpu=16.0,
    memory=131072,  # 128 GiB RAM
    timeout=86400,  # 24h max Modal timeout; re-run with same --run-name to auto-resume
    volumes={str(VOL_MOUNT): volume},
)
def train_4xh100(
    run_name: str = "trackmania_proto",
    dataset_name: str = "diamond_trackmania",
    preset: str = "proto",
    epochs: int = 300,
    batch_size_denoiser: int = 16,
    batch_size_upsampler: int = 4,
    grad_acc_steps: int = 2,
    num_workers: int = 4,
    compile_wm: bool = False,
    resume: bool = True,
    wandb_project: str = "",
    wandb_api_key: str = "",
    extra_args: str = "",
) -> str:
    """Train DIAMOND (denoiser + 5x upsampler) on 4x H100 GPUs using PyTorch DDP."""
    if preset not in ("proto", "full"):
        raise ValueError(f"preset must be 'proto' or 'full', got {preset!r}")

    dataset_root = VOL_MOUNT / "data" / dataset_name
    low_res_dir = dataset_root / "low_res"
    full_res_dir = dataset_root / "full_res"

    # Fail fast before burning H100 time if dataset is missing
    if not (low_res_dir / "train" / "info.pt").exists() or not full_res_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_root}.\n"
            f"Expected:\n"
            f"  {low_res_dir / 'train' / 'info.pt'}\n"
            f"  {full_res_dir}\n"
            f"Upload it first with:\n"
            f"  modal volume put {VOLUME_NAME} data/{dataset_name} /data/{dataset_name}"
        )

    run_dir = VOL_MOUNT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_state = run_dir / "checkpoints" / "state.pt"
    should_resume = bool(resume and ckpt_state.exists())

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
        f"hydra.run.dir={run_dir}",
    ]

    env = os.environ.copy()
    env.setdefault("NCCL_DEBUG", "WARN")
    env.setdefault("OMP_NUM_THREADS", "4")

    if wandb_project and wandb_api_key:
        env["WANDB_API_KEY"] = wandb_api_key
        cmd.extend(
            [
                "wandb.mode=online",
                f"wandb.project={wandb_project}",
                f"wandb.name={run_name}",
            ]
        )
    else:
        cmd.append("wandb.mode=disabled")

    if extra_args.strip():
        cmd.extend(shlex.split(extra_args))

    print(f"[modal] Launching DIAMOND 4x H100 training (resume={should_resume})", flush=True)
    print(f"[modal] Command: {' '.join(cmd)}", flush=True)

    stop_event = threading.Event()
    _start_periodic_commit(stop_event, interval_sec=900)
    try:
        subprocess.run(cmd, cwd=str(DIAMOND_DIR), env=env, check=True)
    finally:
        stop_event.set()
        volume.commit()
        print(f"[modal] Final volume.commit() complete for {run_dir}", flush=True)

    return str(run_dir)


@app.function(
    image=diamond_image,
    cpu=8.0,
    memory=32768,
    timeout=7200,
    volumes={str(VOL_MOUNT): volume},
)
def build_dataset_remote(
    raw_dir: str = "raw_hdf5",
    dataset_name: str = "diamond_trackmania",
    test_fraction: float = 0.10,
) -> str:
    """Cheap CPU-only remote conversion from uploaded raw HDF5s -> DIAMOND full_res + low_res."""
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
        "hardlink",
    ]
    print(f"[modal] Running remote dataset builder: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/opt/tm_wm", check=True)
    volume.commit()
    return str(out_path)


@app.function(
    image=diamond_image,
    cpu=2.0,
    memory=4096,
    timeout=300,
    volumes={str(VOL_MOUNT): volume},
)
def check_status(run_name: str = "trackmania_proto", dataset_name: str = "diamond_trackmania") -> None:
    """Inspect uploaded datasets and checkpoints on the Modal Volume."""
    volume.reload()
    dataset_root = VOL_MOUNT / "data" / dataset_name
    run_dir = VOL_MOUNT / "runs" / run_name

    print(f"=== Volume: {VOLUME_NAME} ===")
    print(f"Dataset dir ({dataset_root}): {'EXISTS' if dataset_root.exists() else 'MISSING'}")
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


@app.local_entrypoint()
def main(
    mode: str = "train",
    run_name: str = "trackmania_proto",
    dataset_name: str = "diamond_trackmania",
    raw_dir: str = "raw_hdf5",
    preset: str = "proto",
    epochs: int = 300,
    batch_size_denoiser: int = 16,
    batch_size_upsampler: int = 4,
    grad_acc_steps: int = 2,
    num_workers: int = 4,
    compile_wm: bool = False,
    no_resume: bool = False,
    wandb_project: str = "",
    extra_args: str = "",
) -> None:
    if mode == "status":
        check_status.remote(run_name=run_name, dataset_name=dataset_name)
    elif mode == "build-dataset":
        out = build_dataset_remote.remote(raw_dir=raw_dir, dataset_name=dataset_name)
        print(f"Built DIAMOND dataset on Modal volume at: {out}")
    elif mode == "train":
        wandb_key = os.environ.get("WANDB_API_KEY", "") if wandb_project else ""
        out = train_4xh100.remote(
            run_name=run_name,
            dataset_name=dataset_name,
            preset=preset,
            epochs=epochs,
            batch_size_denoiser=batch_size_denoiser,
            batch_size_upsampler=batch_size_upsampler,
            grad_acc_steps=grad_acc_steps,
            num_workers=num_workers,
            compile_wm=compile_wm,
            resume=not no_resume,
            wandb_project=wandb_project,
            wandb_api_key=wandb_key,
            extra_args=extra_args,
        )
        print(f"Training finished. Outputs saved on Modal volume at: {out}")
    else:
        raise ValueError(f"Unknown mode {mode!r}. Use 'train', 'build-dataset', or 'status'.")
