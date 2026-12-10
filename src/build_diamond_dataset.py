"""Convert collected Trackmania HDF5 episodes into DIAMOND (csgo branch) format.

Produces the exact directory layout expected by `eloialonso/diamond` (csgo branch):
  <out_dir>/
    full_res/
      batch_000/
        ep_0.hdf5
        ep_1.hdf5
        ...
    low_res/
      train/
        info.pt
        000/00/0/0.pt
        ...
      test/
        info.pt
        000/00/0/0.pt
        ...

Matches DIAMOND's `CSGOHdf5Dataset` and `Dataset` classes verbatim:
  - full_res HDF5 frames are uint8 (H, W, 3) BGR
  - low_res .pt `obs` is uint8 (T, 3, 30, 56) RGB (Episode.load maps [0,255] -> [-1,1])
  - low_res .pt `info["original_file_id"]` = "<parent_dir>/<filename>.hdf5"
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import torch


LOW_RES_H = 30
LOW_RES_W = 56


def diamond_episode_path(directory: Path, episode_id: int) -> Path:
    """Exact replica of DIAMOND's Dataset._get_episode_path(episode_id)."""
    n = 3
    powers = np.arange(n)
    subfolders = np.floor((episode_id % 10 ** (1 + powers)) / 10**powers) * 10**powers
    subfolders_list = [int(x) for x in subfolders[::-1]]
    rel = "/".join(f"{x:0{n - i}d}" for i, x in enumerate(subfolders_list))
    return directory / rel / f"{episode_id}.pt"


class DiamondLowResWriter:
    """Writes episodes in DIAMOND's exact Dataset + Episode .pt format."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.num_episodes = 0
        self.num_steps = 0
        self.start_idx: List[int] = []
        self.lengths: List[int] = []
        self.counter_rew: Counter = Counter()
        self.counter_end: Counter = Counter()

    def add_episode(
        self,
        obs_rgb_uint8_chw: torch.Tensor,
        act: torch.Tensor,
        original_file_id: str,
    ) -> int:
        episode_id = self.num_episodes
        t = int(obs_rgb_uint8_chw.shape[0])
        rew = torch.zeros(t, dtype=torch.float32)
        end = torch.zeros(t, dtype=torch.uint8)
        trunc = torch.zeros(t, dtype=torch.uint8)

        ep_path = diamond_episode_path(self.directory, episode_id)
        ep_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obs": obs_rgb_uint8_chw.to(torch.uint8).cpu(),
            "act": act.to(torch.float32).cpu(),
            "rew": rew,
            "end": end,
            "trunc": trunc,
            "info": {"original_file_id": original_file_id},
        }
        tmp_path = ep_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(ep_path)

        self.start_idx.append(self.num_steps)
        self.lengths.append(t)
        self.num_steps += t
        self.num_episodes += 1
        self.counter_rew.update([0.0] * t)
        self.counter_end.update([0] * t)
        return episode_id

    def finalize(self) -> Path:
        info_path = self.directory / "info.pt"
        state_dict = {
            "is_static": False,
            "num_episodes": self.num_episodes,
            "num_steps": self.num_steps,
            "start_idx": np.array(self.start_idx, dtype=np.int64),
            "lengths": np.array(self.lengths, dtype=np.int64),
            "counter_rew": self.counter_rew,
            "counter_end": self.counter_end,
        }
        torch.save(state_dict, info_path)
        return info_path


def _link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            shutil.copy2(src, dst)
    elif mode == "symlink":
        os.symlink(src.resolve(), dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown link mode: {mode}")


def load_and_downsample_hdf5(
    hdf5_path: Path,
    low_res_h: int = LOW_RES_H,
    low_res_w: int = LOW_RES_W,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read a DIAMOND-format BGR HDF5 file and return (obs_rgb_uint8_NCHW, act_float32)."""
    with h5py.File(hdf5_path, "r") as f:
        num_steps = int(f.attrs.get("num_steps", 0))
        if num_steps <= 0:
            num_steps = sum(1 for k in f.keys() if k.endswith("_x"))

        low_frames = np.empty((num_steps, 3, low_res_h, low_res_w), dtype=np.uint8)
        actions: List[np.ndarray] = []
        for i in range(num_steps):
            bgr = f[f"frame_{i}_x"][:]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (low_res_w, low_res_h), interpolation=cv2.INTER_CUBIC)
            low_frames[i] = np.transpose(resized, (2, 0, 1))
            actions.append(f[f"frame_{i}_y"][:])

    return torch.from_numpy(low_frames), torch.from_numpy(np.asarray(actions, dtype=np.float32))


def _filter_hdf5_files(
    src_files: List[Path],
    min_finishes: int = 0,
    policies: Optional[List[str]] = None,
) -> List[Path]:
    """Optionally filter HDF5 episodes by `num_finishes` and/or `policy_name` attrs."""
    allowed_policies = {p.strip() for p in (policies or []) if p.strip()}
    if min_finishes <= 0 and not allowed_policies:
        return src_files

    kept: List[Path] = []
    for path in src_files:
        with h5py.File(path, "r") as f:
            finishes = int(f.attrs.get("num_finishes", 0))
            policy = str(f.attrs.get("policy_name", ""))
        if min_finishes > 0 and finishes < min_finishes:
            continue
        if allowed_policies and policy not in allowed_policies:
            continue
        kept.append(path)

    print(
        f"Filtered HDF5 episodes: kept {len(kept)} / {len(src_files)} "
        f"(min_finishes={min_finishes}, policies={sorted(allowed_policies) or 'all'})"
    )
    if not kept:
        raise FileNotFoundError(
            f"No .hdf5 episodes matched filter (min_finishes={min_finishes}, policies={sorted(allowed_policies)})"
        )
    return kept


def build_diamond_dataset(
    input_dir: Path,
    out_dir: Path,
    test_fraction: float = 0.10,
    seed: int = 42,
    batch_size: int = 200,
    link_mode: str = "hardlink",
    low_res_h: int = LOW_RES_H,
    low_res_w: int = LOW_RES_W,
    min_finishes: int = 0,
    policies: Optional[List[str]] = None,
) -> Dict[str, int]:
    """Convert all collected *.hdf5 episodes under `input_dir` into DIAMOND format."""
    src_files = sorted(input_dir.rglob("*.hdf5"))
    if not src_files:
        raise FileNotFoundError(f"No .hdf5 episodes found under {input_dir}")
    src_files = _filter_hdf5_files(src_files, min_finishes=min_finishes, policies=policies)

    full_res_dir = out_dir / "full_res"
    low_res_dir = out_dir / "low_res"
    train_writer = DiamondLowResWriter(low_res_dir / "train")
    test_writer = DiamondLowResWriter(low_res_dir / "test")

    rng = np.random.default_rng(seed)
    n_total = len(src_files)
    n_test = max(1, int(round(n_total * test_fraction))) if n_total >= 2 else 0
    perm = rng.permutation(n_total)
    test_indices = set(perm[:n_test].tolist())

    for global_id, src_path in enumerate(src_files):
        batch_dir = full_res_dir / f"batch_{global_id // batch_size:03d}"
        dst_path = batch_dir / f"ep_{global_id}.hdf5"
        _link_or_copy(src_path, dst_path, link_mode)

        obs_low, act = load_and_downsample_hdf5(dst_path, low_res_h=low_res_h, low_res_w=low_res_w)
        file_id = f"{dst_path.parent.name}/{dst_path.name}"
        if global_id in test_indices:
            test_writer.add_episode(obs_low, act, original_file_id=file_id)
        else:
            train_writer.add_episode(obs_low, act, original_file_id=file_id)

    train_writer.finalize()
    test_writer.finalize()

    summary = {
        "total_episodes": n_total,
        "train_episodes": train_writer.num_episodes,
        "train_steps": train_writer.num_steps,
        "test_episodes": test_writer.num_episodes,
        "test_steps": test_writer.num_steps,
    }
    print(f"Built DIAMOND dataset at {out_dir}: {summary}")
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Format collected Trackmania HDF5 episodes for DIAMOND (csgo branch).")
    p.add_argument("--input-dir", type=Path, required=True, help="Directory with collected *.hdf5 episodes")
    p.add_argument("--out-dir", type=Path, required=True, help="Output DIAMOND dataset directory")
    p.add_argument("--test-fraction", type=float, default=0.10, help="Fraction of episodes for test split")
    p.add_argument("--seed", type=int, default=42, help="Split RNG seed")
    p.add_argument("--batch-size", type=int, default=200, help="Episodes per full_res/batch_XXX directory")
    p.add_argument("--link-mode", choices=["hardlink", "symlink", "copy"], default="hardlink")
    p.add_argument("--min-finishes", type=int, default=0, help="Keep only episodes with num_finishes >= N")
    p.add_argument("--policies", type=str, default="", help="Comma-separated policy_name whitelist (optional)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    policies_list = [p.strip() for p in args.policies.split(",") if p.strip()] if args.policies else None
    build_diamond_dataset(
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        test_fraction=args.test_fraction,
        seed=args.seed,
        batch_size=args.batch_size,
        link_mode=args.link_mode,
        min_finishes=args.min_finishes,
        policies=policies_list,
    )


if __name__ == "__main__":
    main()
