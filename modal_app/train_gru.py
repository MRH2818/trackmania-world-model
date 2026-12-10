"""Train an action-conditioned GRU World Model for Trackmania on Modal.

Reads raw HDF5 episodes from `/vol/raw_hdf5` on `trackmania-diamond-vol` and
saves checkpoints to `/vol/runs/<run_name>/checkpoints/gru.pt`.

Usage:
    modal run modal_app/train_gru.py --run-name a01_gru --epochs 50
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import time
from typing import List, Tuple

import modal

APP_NAME = "tm-gru-train"
VOLUME_NAME = "trackmania-diamond-vol"
VOL_MOUNT = Path("/vol")
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

gru_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.1",
        "h5py==3.11.0",
        "numpy==1.26.0",
        "tqdm==4.66.4",
    )
    .add_local_file(
        REPO_ROOT / "src" / "gru_world_model.py",
        remote_path="/opt/tm_wm/gru_world_model.py",
    )
)


@app.function(
    image=gru_image,
    gpu="L4",
    cpu=8,
    timeout=60 * 60 * 6,
    volumes={str(VOL_MOUNT): volume},
)
def train_gru_remote(
    run_name: str = "a01_gru",
    epochs: int = 50,
    batch_size: int = 16,
    seq_len: int = 16,
    lr: float = 3e-4,
    steps_per_epoch: int = 250,
) -> None:
    import sys
    sys.path.insert(0, "/opt/tm_wm")

    import h5py
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from gru_world_model import GRUWorldModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidate_dirs = [
        VOL_MOUNT / "data" / "--detach" / "full_res" / "train",
        VOL_MOUNT / "data" / "raw_hdf5",
        VOL_MOUNT / "raw_hdf5",
    ]
    raw_dir = next((d for d in candidate_dirs if d.exists()), candidate_dirs[0])
    hdf5_files = sorted(raw_dir.rglob("*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No .hdf5 files found in {raw_dir}")

    print(f"[tm-gru] Found {len(hdf5_files)} HDF5 episodes in {raw_dir}", flush=True)

    ckpt_dir = VOL_MOUNT / "runs" / run_name / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "gru.pt"

    model = GRUWorldModel(
        action_dim=6,
        latent_dim=256,
        action_emb_dim=64,
        hidden_dim=512,
        num_layers=1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    start_epoch = 0

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"[tm-gru] Resumed from {ckpt_path} at epoch {start_epoch}", flush=True)

    class TrackmaniaSeqDataset(Dataset):
        def __init__(self, files: List[Path], length: int, seq_len_: int) -> None:
            self.files = files
            self.length = length
            self.seq_len = seq_len_

        def __len__(self) -> int:
            return self.length

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ep_path = random.choice(self.files)
            with h5py.File(ep_path, "r") as f:
                num_steps = int(f.attrs.get("num_steps", 1000))
                max_start = max(0, num_steps - (self.seq_len + 1))
                t0 = random.randint(0, max_start)

                ep_frames = []
                ep_actions = []
                for t in range(t0, t0 + self.seq_len + 1):
                    bgr = f[f"frame_{t}_x"][:]
                    ep_frames.append(bgr[..., ::-1].copy())
                    if t < t0 + self.seq_len:
                        ep_actions.append(f[f"frame_{t}_y"][:].astype(np.float32))

            x = torch.from_numpy(np.stack(ep_frames, axis=0)).permute(0, 3, 1, 2).float()
            x = x / 127.5 - 1.0
            a = torch.from_numpy(np.stack(ep_actions, axis=0)).float()
            return x[:-1], a, x[1:]

    dataset = TrackmaniaSeqDataset(hdf5_files, length=steps_per_epoch * batch_size, seq_len_=seq_len)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=8,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
    )

    for epoch in range(start_epoch, epochs):
        model.train()
        t_start = time.time()
        total_loss = 0.0
        print(f"[tm-gru] Starting epoch {epoch + 1}/{epochs}...", flush=True)

        for step, (x_in, a_in, x_target) in enumerate(loader, start=1):
            x_in = x_in.to(device, non_blocking=True)
            a_in = a_in.to(device, non_blocking=True)
            x_target = x_target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = model.forward_sequence(x_in, a_in)
                loss = F.l1_loss(pred, x_target) + 0.1 * F.mse_loss(pred, x_target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

            if step % 25 == 0 or step == 1:
                print(
                    f"[tm-gru] Epoch {epoch + 1}/{epochs} | step {step}/{steps_per_epoch} | "
                    f"loss={loss.item():.4f} | {time.time() - t_start:.1f}s",
                    flush=True,
                )

        avg_loss = total_loss / steps_per_epoch
        elapsed = time.time() - t_start
        print(
            f"[tm-gru] Epoch {epoch + 1}/{epochs} done | avg_loss={avg_loss:.4f} | {elapsed:.1f}s",
            flush=True,
        )

        if (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": {
                        "action_dim": 6,
                        "latent_dim": 256,
                        "action_emb_dim": 64,
                        "hidden_dim": 512,
                        "num_layers": 1,
                    },
                },
                ckpt_path,
            )
            volume.commit()
            print(f"[tm-gru] Saved checkpoint to {ckpt_path}", flush=True)


@app.local_entrypoint()
def main(
    run_name: str = "a01_gru",
    epochs: int = 50,
    batch_size: int = 16,
    seq_len: int = 16,
    lr: float = 3e-4,
    steps_per_epoch: int = 250,
) -> None:
    train_gru_remote.remote(
        run_name=run_name,
        epochs=epochs,
        batch_size=batch_size,
        seq_len=seq_len,
        lr=lr,
        steps_per_epoch=steps_per_epoch,
    )
