"""Interactive browser-playable Trackmania DIAMOND world model on Modal.

Serves a dark-theme WebSocket driving UI (`modal_app/play_ui.html`) backed by our
trained DIAMOND denoiser + 5x neural upsampler (150x280) and live physics
conditioning (`gravity_scale`, `speed_scale`) on 1x NVIDIA L4 GPU.

Deploy once:
    modal deploy modal_app/play_diamond.py
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "tm-play"
VOLUME_NAME = "trackmania-diamond-vol"
VOL_MOUNT_POSIX = "/vol"
VOL_MOUNT = Path(VOL_MOUNT_POSIX)
DIAMOND_DIR_POSIX = "/opt/diamond"
UI_HTML_REMOTE = "/opt/tm_wm/play_ui.html"

DEFAULT_RUN_NAME = os.environ.get("TM_PLAY_RUN_NAME", "a01_proto")
DEFAULT_GRU_RUN_NAME = os.environ.get("TM_PLAY_GRU_RUN_NAME", "a01_gru")
DEFAULT_DATASET_NAME = os.environ.get("TM_PLAY_DATASET", "diamond_trackmania")
DEFAULT_PRESET = os.environ.get("TM_PLAY_PRESET", "proto")
TARGET_FPS = 16.67
IDLE_PAUSE_SEC = 90.0
MAX_SPAWNS = 32
CKPT_REFRESH_INTERVAL_SEC = 60.0

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

# Mirror diamond_image's exact base layers so Modal reuses cached PyTorch + DIAMOND layers,
# then install FastAPI before adding local files.
play_image = (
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
    .pip_install("fastapi", "uvicorn[standard]", "protobuf<5")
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
    .add_local_file(
        REPO_ROOT / "modal_app" / "play_ui.html",
        remote_path=UI_HTML_REMOTE,
    )
    .add_local_dir(
        REPO_ROOT / "src",
        remote_path="/opt/tm_wm/src",
    )
)

with play_image.imports():
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, JSONResponse


def _pack_frame(frame_idx: int, fps_x10: int, jpeg_bytes: bytes) -> bytes:
    return struct.pack("!II", max(0, frame_idx), max(0, fps_x10)) + jpeg_bytes


@app.cls(
    image=play_image,
    gpu="L4",
    cpu=4.0,
    memory=32768,
    volumes={VOL_MOUNT_POSIX: volume},
    scaledown_window=300,
    max_containers=2,
    timeout=3600,
)
@modal.concurrent(max_inputs=8)
class DiamondPlayer:
    """Modal GPU worker streaming interactive DIAMOND rollouts over WebSockets."""

    @modal.enter()
    def startup(self) -> None:
        self._ready_event = threading.Event()
        self._gpu_lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._last_refresh_check: float = 0.0
        self._load_error: Optional[str] = None
        self._last_ws_error: Optional[str] = None
        self._load_status: str = "Initializing GPU container…"
        self._spawns: List[Dict[str, Any]] = []
        self._ckpt_path: Optional[Path] = None
        self._ckpt_mtime_ns: int = 0
        self._ckpt_name: str = ""
        self._ckpt_epoch: int = 0
        self.device = None
        self.agent = None
        self.sampler_den = None
        self.sampler_up = None
        self.upsampling_factor: int = 5
        self.gru_model: Any = None
        self.gru_available: bool = False
        self._gru_ckpt_path: Optional[Path] = None
        self._gru_ckpt_mtime_ns: int = 0
        self._gru_ckpt_name: str = ""
        self._gru_epoch: int = 0
        self._gru_error: Optional[str] = None

        threading.Thread(target=self._load_model, daemon=True).start()

    def _encode_jpeg_from_rgb_uint8(self, rgb: Any) -> bytes:
        import cv2

        bgr = rgb[:, :, ::-1]
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("cv2.imencode('.jpg') failed")
        return bytes(buf)

    def _encode_jpeg_from_tensor(self, frame_chw: Any) -> bytes:
        import numpy as np

        rgb = ((frame_chw.clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        return self._encode_jpeg_from_rgb_uint8(rgb)

    @staticmethod
    def _parse_epoch_from_name(path: Path) -> Optional[int]:
        m = re.search(r"epoch[_-]?(\d+)", path.stem, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
        m = re.search(r"(\d+)$", path.stem)
        return int(m.group(1)) if m else None

    def _find_checkpoint(self, run_name: str) -> Tuple[Path, int]:
        ckpt_root = VOL_MOUNT / "runs" / run_name / "checkpoints"
        numbered: List[Tuple[int, int, Path]] = []
        for search_dir in (ckpt_root / "agent_versions", ckpt_root):
            if not search_dir.exists():
                continue
            for p in search_dir.glob("agent_epoch_*.pt"):
                if not p.is_file():
                    continue
                ep = self._parse_epoch_from_name(p) or 0
                try:
                    mtime_ns = p.stat().st_mtime_ns
                except OSError:
                    mtime_ns = 0
                numbered.append((ep, mtime_ns, p))
        if numbered:
            numbered.sort(key=lambda item: (item[0], item[1]))
            ep, _, path = numbered[-1]
            return path, ep

        fallback = ckpt_root / "agent.pt"
        if fallback.exists():
            return fallback, 0
        raise FileNotFoundError(f"No checkpoints found under {ckpt_root}")

    def _find_gru_checkpoint(self, run_name: str) -> Optional[Path]:
        ckpt_root = VOL_MOUNT / "runs" / run_name / "checkpoints"
        if not ckpt_root.exists():
            return None

        numbered: List[Tuple[int, int, Path]] = []
        for search_dir in (ckpt_root / "gru_versions", ckpt_root):
            if not search_dir.exists():
                continue
            for p in search_dir.glob("gru_epoch_*.pt"):
                if not p.is_file():
                    continue
                ep = self._parse_epoch_from_name(p) or 0
                try:
                    mtime_ns = p.stat().st_mtime_ns
                except OSError:
                    mtime_ns = 0
                numbered.append((ep, mtime_ns, p))

        best_numbered: Optional[Tuple[int, int, Path]] = None
        if numbered:
            numbered.sort(key=lambda item: (item[0], item[1]))
            best_numbered = numbered[-1]

        latest_file = ckpt_root / "gru.pt"
        if latest_file.is_file():
            try:
                latest_mtime = latest_file.stat().st_mtime_ns
            except OSError:
                latest_mtime = 0
            if best_numbered is None or latest_mtime >= best_numbered[1]:
                return latest_file

        return best_numbered[2] if best_numbered is not None else None

    def _load_diamond_weights(self, ckpt_path: Path, ckpt_epoch: int) -> None:
        import torch

        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        with self._gpu_lock:
            self.agent.load_state_dict(sd, strict=False)
            self._ckpt_path = ckpt_path
            self._ckpt_mtime_ns = ckpt_path.stat().st_mtime_ns
            self._ckpt_name = ckpt_path.name
            self._ckpt_epoch = ckpt_epoch
        del sd

    def _load_gru_weights(self, gru_ckpt_path: Path) -> None:
        import torch

        if "/opt/tm_wm/src" not in sys.path:
            sys.path.insert(0, "/opt/tm_wm/src")
        from gru_world_model import GRUWorldModel

        gru_ckpt = torch.load(gru_ckpt_path, map_location="cpu", weights_only=False)
        gru_cfg = gru_ckpt.get("config", {})
        new_model = GRUWorldModel(**gru_cfg)
        new_model.load_state_dict(gru_ckpt["model"])
        new_model = new_model.to(self.device).eval()

        raw_epoch = gru_ckpt.get("epoch")
        if raw_epoch is not None:
            gru_epoch = int(raw_epoch) + 1
        else:
            gru_epoch = self._parse_epoch_from_name(gru_ckpt_path) or 0

        with self._gpu_lock:
            self.gru_model = new_model
            self._gru_ckpt_path = gru_ckpt_path
            self._gru_ckpt_mtime_ns = gru_ckpt_path.stat().st_mtime_ns
            self._gru_ckpt_name = gru_ckpt_path.name
            self._gru_epoch = gru_epoch
            self.gru_available = True
            self._gru_error = None
        del gru_ckpt

    def _refresh_checkpoints_if_needed(self, force: bool = False) -> bool:
        if not self._ready_event.is_set() or self._load_error is not None:
            return False
        now = time.monotonic()
        if not force and (now - self._last_refresh_check) < CKPT_REFRESH_INTERVAL_SEC:
            return False
        if not self._refresh_lock.acquire(blocking=False):
            return False
        updated = False
        try:
            self._last_refresh_check = time.monotonic()
            volume.reload()

            try:
                latest_path, latest_epoch = self._find_checkpoint(DEFAULT_RUN_NAME)
                latest_mtime = latest_path.stat().st_mtime_ns
                is_newer_diamond = (
                    self._ckpt_path is None
                    or latest_epoch > self._ckpt_epoch
                    or (latest_epoch == self._ckpt_epoch and (latest_path != self._ckpt_path or latest_mtime > self._ckpt_mtime_ns))
                )
                if is_newer_diamond:
                    self._load_diamond_weights(latest_path, latest_epoch)
                    updated = True
                    print(
                        f"[tm-play] Hot-reloaded DIAMOND checkpoint: {latest_path.name} (ep={latest_epoch})",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[tm-play] DIAMOND checkpoint refresh skipped: {exc}", flush=True)

            try:
                latest_gru = self._find_gru_checkpoint(DEFAULT_GRU_RUN_NAME)
                if latest_gru is not None:
                    latest_gru_mtime = latest_gru.stat().st_mtime_ns
                    is_newer_gru = (
                        not self.gru_available
                        or self._gru_ckpt_path is None
                        or latest_gru != self._gru_ckpt_path
                        or latest_gru_mtime > self._gru_ckpt_mtime_ns
                    )
                    if is_newer_gru:
                        self._load_gru_weights(latest_gru)
                        updated = True
                        print(
                            f"[tm-play] Hot-reloaded GRU checkpoint: {latest_gru.name} (ep={self._gru_epoch})",
                            flush=True,
                        )
            except Exception as exc:
                self._gru_error = str(exc)
                print(f"[tm-play] GRU checkpoint refresh skipped: {exc}", flush=True)
        except Exception as exc:
            print(f"[tm-play] Volume reload during checkpoint refresh failed: {exc}", flush=True)
        finally:
            self._refresh_lock.release()
        return updated

    def _load_spawns(self, low_res_dir: Path, full_res_dir: Path, ctx_len: int, up_ctx_len: int) -> List[Dict[str, Any]]:
        import h5py
        import numpy as np
        import torch

        low_test_dir = low_res_dir / "test"
        test_pts = sorted(p for p in low_test_dir.rglob("*.pt") if p.name != "info.pt")
        if not test_pts:
            raise FileNotFoundError(f"No test .pt episodes found under {low_test_dir}")

        rng = np.random.default_rng(42)
        perm = rng.permutation(len(test_pts))
        preferred: List[Dict[str, Any]] = []
        fallback: List[Dict[str, Any]] = []

        for idx in perm:
            if len(preferred) >= MAX_SPAWNS:
                break
            pt_path = test_pts[int(idx)]
            ep = torch.load(pt_path, map_location="cpu", weights_only=False)
            h5_path = full_res_dir / ep["info"]["original_file_id"]
            if not h5_path.exists():
                continue

            t_max = int(ep["obs"].shape[0])
            min_ctx = max(ctx_len, up_ctx_len)
            if t_max < min_ctx + 20:
                continue

            ep_preferred: List[Tuple[float, int]] = []
            ep_fallback: List[Tuple[float, int]] = []

            max_start = max(min_ctx + 1, t_max - min_ctx - 16)
            for start_t in range(15, max_start, 20):
                if start_t + min_ctx > t_max:
                    continue
                act_win = ep["act"][start_t : start_t + min_ctx]
                nom_grav = float((act_win[:, 4] - 1.0).abs().max().item()) < 0.05
                nom_spd = float((act_win[:, 5] - 1.0).abs().max().item()) < 0.05
                gas_frac = float((act_win[:, 0] > 0.5).float().mean().item())

                look_end = min(t_max, start_t + min_ctx + 12)
                obs_win = ep["obs"][start_t:look_end].float()
                diffs = (obs_win[1:] - obs_win[:-1]).abs().mean(dim=(1, 2, 3))
                mean_diff = float(diffs.mean().item()) if diffs.numel() > 0 else 0.0
                max_diff = float(diffs.max().item()) if diffs.numel() > 0 else 0.0

                if nom_grav and nom_spd and gas_frac >= 0.70 and 3.0 <= mean_diff <= 22.0 and max_diff <= 28.0:
                    ep_preferred.append((mean_diff, start_t))
                elif nom_grav and nom_spd and mean_diff >= 1.5:
                    ep_fallback.append((mean_diff, start_t))

            chosen_starts: List[int] = []
            if ep_preferred:
                ep_preferred.sort(key=lambda x: x[0], reverse=True)
                chosen_starts = [s for _, s in ep_preferred[:2]]
                target_bucket = preferred
            elif ep_fallback and len(fallback) < MAX_SPAWNS:
                ep_fallback.sort(key=lambda x: x[0], reverse=True)
                chosen_starts = [ep_fallback[0][1]]
                target_bucket = fallback
            else:
                continue

            with h5py.File(h5_path, "r") as hf:
                for start_t in chosen_starts:
                    low_obs = ep["obs"][start_t : start_t + ctx_len].float().div(127.5).sub(1.0).unsqueeze(0).contiguous()
                    act = ep["act"][start_t : start_t + ctx_len].float().unsqueeze(0).contiguous()

                    full_ctx_len = max(ctx_len, up_ctx_len)
                    full_frames: List[Any] = []
                    for ti in range(start_t + ctx_len - full_ctx_len, start_t + ctx_len):
                        bgr = hf[f"frame_{ti}_x"][:]
                        rgb = bgr[:, :, ::-1].copy()
                        full_frames.append(rgb)

                    full_tensors = [
                        torch.from_numpy(rgb).permute(2, 0, 1).float().div(127.5).sub(1.0)
                        for rgb in full_frames
                    ]
                    all_full_obs = torch.stack(full_tensors, dim=0).unsqueeze(0).contiguous()
                    full_obs = all_full_obs[:, -up_ctx_len:].contiguous()
                    initial_jpeg = self._encode_jpeg_from_rgb_uint8(full_frames[-1])
                    target_bucket.append(
                        {
                            "low_obs": low_obs,
                            "full_obs": full_obs,
                            "gru_ctx_obs": all_full_obs[:, -ctx_len:].contiguous(),
                            "act": act,
                            "initial_jpeg": initial_jpeg,
                            "episode": h5_path.name,
                            "start_t": start_t,
                        }
                    )

        spawns = (preferred + fallback)[:MAX_SPAWNS]
        if not spawns:
            raise RuntimeError("Could not preload any valid held-out test spawn clips.")
        return spawns

    def _load_model(self) -> None:
        try:
            self._load_status = "Syncing Modal Volume…"
            volume.reload()

            import torch
            from hydra import compose, initialize_config_dir
            from hydra.utils import instantiate
            from omegaconf import OmegaConf

            if not OmegaConf.has_resolver("eval"):
                OmegaConf.register_new_resolver("eval", eval)

            if DIAMOND_DIR_POSIX + "/src" not in sys.path:
                sys.path.insert(0, DIAMOND_DIR_POSIX + "/src")
            try:
                import wandb  # noqa: F401
            except Exception:
                import types

                stub = types.ModuleType("wandb")
                stub.run = None
                stub.config = {}
                stub.init = lambda *a, **kw: None
                stub.log = lambda *a, **kw: None
                stub.finish = lambda *a, **kw: None
                stub.Image = lambda *a, **kw: None
                stub.Video = lambda *a, **kw: None
                sys.modules["wandb"] = stub
            from models.diffusion import DiffusionSampler
            from trainer import Trainer

            self._load_status = "Locating latest DIAMOND checkpoint…"
            ckpt_path, ckpt_epoch = self._find_checkpoint(DEFAULT_RUN_NAME)
            self._ckpt_name = ckpt_path.name
            self._ckpt_epoch = ckpt_epoch

            dataset_root = VOL_MOUNT / "data" / DEFAULT_DATASET_NAME
            low_res_dir = dataset_root / "low_res"
            full_res_dir = dataset_root / "full_res"

            play_root = Path("/tmp/play_run")
            shutil.rmtree(play_root, ignore_errors=True)
            play_root.mkdir(parents=True, exist_ok=True)
            os.chdir(play_root)

            self._load_status = f"Building DIAMOND architecture ({DEFAULT_PRESET})…"
            with initialize_config_dir(version_base="1.1", config_dir=f"{DIAMOND_DIR_POSIX}/config"):
                cfg = compose(
                    config_name="trainer",
                    overrides=[
                        "env=trackmania",
                        f"agent=trackmania_{DEFAULT_PRESET}",
                        f"env.path_data_low_res={low_res_dir}",
                        f"env.path_data_full_res={full_res_dir}",
                        "common.devices=0",
                        "common.resume=False",
                        "training.compile_wm=False",
                        "wandb.mode=disabled",
                    ],
                )

            hydra_dir = play_root / ".hydra"
            hydra_dir.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(cfg, hydra_dir / "config.yaml")

            self.device = torch.device("cuda:0")
            trainer = Trainer(cfg, Path(DIAMOND_DIR_POSIX))
            self.agent = trainer.agent.to(self.device).eval()
            del trainer
            torch.cuda.empty_cache()

            self._load_status = f"Loading weights ({ckpt_path.name})…"
            self._load_diamond_weights(ckpt_path, ckpt_epoch)

            def make_sampler(sampler_cfg: Any, denoiser_mod: Any) -> Any:
                try:
                    obj = instantiate(sampler_cfg, denoiser=denoiser_mod)
                    if hasattr(obj, "sample"):
                        return obj
                except Exception:
                    pass
                return DiffusionSampler(denoiser_mod, instantiate(sampler_cfg))

            self.sampler_den = make_sampler(cfg.world_model_env.diffusion_sampler_next_obs, self.agent.denoiser)
            self.sampler_up = None
            if getattr(self.agent, "upsampler", None) is not None and hasattr(cfg.world_model_env, "diffusion_sampler_upsampling"):
                self.sampler_up = make_sampler(cfg.world_model_env.diffusion_sampler_upsampling, self.agent.upsampler)
            self.upsampling_factor = int(cfg.agent.upsampler.upsampling_factor)

            ctx_len = int(cfg.agent.denoiser.inner_model.num_steps_conditioning)
            up_ctx_len = int(cfg.agent.upsampler.inner_model.num_steps_conditioning)

            self._load_status = "Preloading held-out A01-Race test clips…"
            self._spawns = self._load_spawns(low_res_dir, full_res_dir, ctx_len=ctx_len, up_ctx_len=up_ctx_len)

            self._load_status = "Loading GRU world model…"
            self.gru_model = None
            self.gru_available = False
            self._gru_ckpt_path = None
            self._gru_ckpt_mtime_ns = 0
            self._gru_ckpt_name = ""
            self._gru_epoch = 0
            self._gru_error = None
            gru_ckpt_path = self._find_gru_checkpoint(DEFAULT_GRU_RUN_NAME)
            if gru_ckpt_path is not None:
                try:
                    self._load_gru_weights(gru_ckpt_path)
                    print(
                        f"[tm-play] Loaded GRU world model from {gru_ckpt_path} (epoch {self._gru_epoch})",
                        flush=True,
                    )
                except Exception as gru_exc:
                    self.gru_model = None
                    self.gru_available = False
                    self._gru_error = str(gru_exc)
                    print(f"[tm-play] Failed to load GRU checkpoint {gru_ckpt_path}: {gru_exc}", flush=True)
            else:
                print(
                    f"[tm-play] No GRU checkpoint found under {VOL_MOUNT / 'runs' / DEFAULT_GRU_RUN_NAME / 'checkpoints'}; GRU mode disabled",
                    flush=True,
                )
            self._last_refresh_check = time.monotonic()

            self._load_status = "Warming up CUDA kernels…"
            warmup_session = self._new_session(random.Random(0))
            self._step_once(warmup_session, [1.0, 0.0, 0.0, 0.0, 1.0, 1.0], model_type="diamond")
            if self.gru_available:
                self._step_once(warmup_session, [1.0, 0.0, 0.0, 0.0, 1.0, 1.0], model_type="gru")
            del warmup_session
            torch.cuda.synchronize()

            self._load_status = "Ready"
            print(
                f"[tm-play] Ready: ckpt={self._ckpt_name} (ep={self._ckpt_epoch}), "
                f"spawns={len(self._spawns)}, upsampler={self.sampler_up is not None}, "
                f"gru={self.gru_available} (ep={self._gru_epoch})",
                flush=True,
            )
        except Exception as exc:
            import traceback

            self._load_error = f"{exc}\n{traceback.format_exc()}"
            self._load_status = f"Load error: {exc}"
            print(f"[tm-play] Failed to load model:\n{self._load_error}", flush=True)
        finally:
            self._ready_event.set()

    def _new_session(self, rng: random.Random) -> Dict[str, Any]:
        import torch

        spawn = rng.choice(self._spawns)
        act_buf = spawn["act"].to(self.device)
        gru_ctx_obs = spawn["gru_ctx_obs"].to(self.device)
        gru_h = None
        if self.gru_model is not None and gru_ctx_obs.shape[1] > 1:
            with self._gpu_lock, torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, gru_h = self.gru_model.forward_sequence(gru_ctx_obs[:, :-1], act_buf[:, :-1])
        return {
            "obs_buf": spawn["low_obs"].to(self.device),
            "obs_full_buf": spawn["full_obs"].to(self.device),
            "act_buf": act_buf,
            "gru_frame": gru_ctx_obs[:, -1],
            "gru_h": gru_h,
            "initial_jpeg": spawn["initial_jpeg"],
            "frame_idx": 0,
        }

    def _step_once(self, session: Dict[str, Any], action_vec: List[float], model_type: str = "diamond") -> bytes:
        import torch
        import torch.nn.functional as F

        with self._gpu_lock:
            act_t = torch.tensor(action_vec, dtype=torch.float32, device=self.device).view(1, 6)

            if model_type == "gru" and self.gru_model is not None:
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    next_full, next_h = self.gru_model.step(session["gru_frame"], act_t, session["gru_h"])
                next_full = next_full.float()
                session["gru_frame"] = next_full
                session["gru_h"] = next_h
                session["frame_idx"] += 1
                return self._encode_jpeg_from_tensor(next_full[0])

            session["act_buf"][:, -1] = act_t

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                next_low, _ = self.sampler_den.sample(session["obs_buf"], session["act_buf"])
                next_low = (next_low[:, -1] if next_low.ndim == 5 else next_low).float()

                if self.sampler_up is not None:
                    low_res_up = F.interpolate(
                        next_low, scale_factor=self.upsampling_factor, mode="bicubic"
                    ).unsqueeze(1)
                    up_cond = torch.cat((session["obs_full_buf"], low_res_up), dim=1)
                    next_full, _ = self.sampler_up.sample(up_cond, None)
                    next_full = (next_full[:, -1] if next_full.ndim == 5 else next_full).float()
                else:
                    next_full = F.interpolate(
                        next_low, scale_factor=self.upsampling_factor, mode="bicubic", align_corners=False
                    ).float()

            session["obs_buf"] = session["obs_buf"].roll(-1, dims=1)
            session["obs_buf"][:, -1] = next_low
            session["act_buf"] = session["act_buf"].roll(-1, dims=1)
            session["obs_full_buf"] = session["obs_full_buf"].roll(-1, dims=1)
            session["obs_full_buf"][:, -1] = next_full
            session["frame_idx"] += 1

            return self._encode_jpeg_from_tensor(next_full[0])

    @modal.asgi_app(label="tm-play")
    def play(self) -> Any:
        web_app = FastAPI(title="Trackmania World Model")
        html_cache = Path(UI_HTML_REMOTE).read_text(encoding="utf-8")

        @web_app.get("/")
        async def index() -> HTMLResponse:
            return HTMLResponse(html_cache)

        @web_app.get("/health")
        async def health(refresh: bool = False) -> JSONResponse:
            if refresh:
                await asyncio.to_thread(self._refresh_checkpoints_if_needed, True)
            return JSONResponse(
                {
                    "ok": self._load_error is None,
                    "ready": self._ready_event.is_set() and self._load_error is None,
                    "status": self._load_status,
                    "error": self._load_error,
                    "last_ws_error": self._last_ws_error,
                    "checkpoint": self._ckpt_name,
                    "epoch": self._ckpt_epoch,
                    "gru_available": self.gru_available,
                    "gru_checkpoint": self._gru_ckpt_name,
                    "gru_epoch": self._gru_epoch,
                    "gru_error": self._gru_error,
                    "num_spawns": len(self._spawns),
                }
            )

        @web_app.websocket("/ws")
        async def ws_endpoint(websocket: WebSocket) -> None:
            await websocket.accept()
            try:
                while not self._ready_event.is_set():
                    await websocket.send_json(
                        {
                            "type": "status",
                            "state": "loading",
                            "message": self._load_status,
                        }
                    )
                    await asyncio.sleep(0.5)

                if self._load_error is not None:
                    await websocket.send_json(
                        {
                            "type": "status",
                            "state": "error",
                            "message": self._load_error.splitlines()[0],
                        }
                    )
                    await websocket.close(code=1011)
                    return

                await asyncio.to_thread(self._refresh_checkpoints_if_needed)

                rng = random.Random()
                session = await asyncio.to_thread(self._new_session, rng)
                state: Dict[str, Any] = {
                    "action": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                    "paused": False,
                    "reset_requested": False,
                    "model_type": "diamond",
                    "last_activity": time.monotonic(),
                }

                await websocket.send_json(
                    {
                        "type": "meta",
                        "checkpoint": self._ckpt_name,
                        "epoch": self._ckpt_epoch,
                        "gru_available": self.gru_available,
                        "gru_epoch": self._gru_epoch,
                        "model": state["model_type"],
                    }
                )
                await websocket.send_json({"type": "status", "state": "ready"})
                await websocket.send_bytes(_pack_frame(0, 0, session["initial_jpeg"]))

                async def receiver() -> None:
                    while True:
                        raw = await websocket.receive_text()
                        state["last_activity"] = time.monotonic()
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(msg, dict):
                            continue
                        msg_type = msg.get("type")
                        if msg_type == "input":
                            gas = 1.0 if float(msg.get("gas", 0)) > 0.5 else 0.0
                            brake = 1.0 if float(msg.get("brake", 0)) > 0.5 else 0.0
                            left = 1.0 if float(msg.get("left", 0)) > 0.5 else 0.0
                            right = 1.0 if float(msg.get("right", 0)) > 0.5 else 0.0
                            if left > 0.5 and right > 0.5:
                                left = 0.0
                                right = 0.0
                            grav = min(2.0, max(0.4, float(msg.get("gravity", 1.0))))
                            spd = min(1.5, max(0.6, float(msg.get("speed", 1.0))))
                            state["action"] = [gas, brake, left, right, grav, spd]
                        elif msg_type == "reset":
                            state["reset_requested"] = True
                            state["paused"] = False
                        elif msg_type == "pause":
                            state["paused"] = bool(msg.get("paused", False))
                        elif msg_type == "set_model":
                            await asyncio.to_thread(self._refresh_checkpoints_if_needed)
                            req = str(msg.get("model", "diamond")).lower()
                            if req == "gru" and self.gru_available:
                                state["model_type"] = "gru"
                            else:
                                state["model_type"] = "diamond"
                            state["reset_requested"] = True
                            state["paused"] = False
                            await websocket.send_json(
                                {
                                    "type": "meta",
                                    "checkpoint": self._ckpt_name,
                                    "epoch": self._ckpt_epoch,
                                    "gru_available": self.gru_available,
                                    "gru_epoch": self._gru_epoch,
                                    "model": state["model_type"],
                                }
                            )
                            await websocket.send_json({"type": "status", "state": "ready"})

                async def renderer() -> None:
                    nonlocal session
                    step_budget = 1.0 / TARGET_FPS
                    fps_ema = 0.0
                    while True:
                        if state["reset_requested"]:
                            state["reset_requested"] = False
                            session = await asyncio.to_thread(self._new_session, rng)
                            fps_ema = 0.0
                            await websocket.send_bytes(_pack_frame(0, 0, session["initial_jpeg"]))
                            await asyncio.sleep(0.02)
                            continue

                        if not state["paused"] and (time.monotonic() - state["last_activity"] > IDLE_PAUSE_SEC):
                            state["paused"] = True
                            await websocket.send_json(
                                {
                                    "type": "status",
                                    "state": "paused",
                                    "message": "Paused due to inactivity.",
                                }
                            )

                        if state["paused"]:
                            await asyncio.sleep(0.05)
                            continue

                        t0 = time.perf_counter()
                        action_vec = list(state["action"])
                        model_type = state["model_type"]
                        jpeg_bytes = await asyncio.to_thread(self._step_once, session, action_vec, model_type)
                        elapsed = time.perf_counter() - t0
                        if elapsed < step_budget:
                            await asyncio.sleep(step_budget - elapsed)

                        total_dt = max(time.perf_counter() - t0, 1e-4)
                        inst_fps = 1.0 / total_dt
                        fps_ema = inst_fps if fps_ema <= 0.0 else (0.75 * fps_ema + 0.25 * inst_fps)
                        await websocket.send_bytes(
                            _pack_frame(session["frame_idx"], int(round(fps_ema * 10)), jpeg_bytes)
                        )

                recv_task = asyncio.create_task(receiver())
                rend_task = asyncio.create_task(renderer())
                done, pending = await asyncio.wait(
                    {recv_task, rend_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    exc = task.exception()
                    if exc is not None and not isinstance(exc, WebSocketDisconnect):
                        raise exc
            except WebSocketDisconnect:
                pass
            except Exception as exc:
                import traceback

                self._last_ws_error = f"{exc}\n{traceback.format_exc()}"
                print(f"[tm-play] WebSocket error:\n{self._last_ws_error}", flush=True)
                try:
                    await websocket.send_json(
                        {
                            "type": "status",
                            "state": "error",
                            "message": str(exc),
                        }
                    )
                except Exception:
                    pass
                try:
                    await websocket.close(code=1011)
                except Exception:
                    pass

        return web_app
