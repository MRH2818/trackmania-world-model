"""Validate a formatted DIAMOND Trackmania dataset and inspect action coverage."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import h5py
import numpy as np
import torch

from .actions import CONTROL_NAMES, NUM_ACTIONS, NUM_CONTROLS, TrackmaniaAction
from .build_diamond_dataset import diamond_episode_path
from .telemetry import NUM_STATE_FEATURES, STATE_INDEX


def verify_diamond_dataset(
    dataset_dir: Path,
    contact_sheet_out: Optional[Path] = None,
    step_period_ms: int = 60,
) -> Dict[str, object]:
    full_res_dir = dataset_dir / "full_res"
    low_res_dir = dataset_dir / "low_res"

    hdf5_files = sorted(full_res_dir.rglob("*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No full_res HDF5 files found in {full_res_dir}")

    policy_counts: Counter = Counter()
    control_totals = np.zeros(NUM_CONTROLS, dtype=np.int64)
    gravity_vals: List[float] = []
    speed_vals: List[float] = []
    nominal_frames = 0
    combo_counts: Counter = Counter()
    total_frames = 0
    telemetry_episodes = 0
    telemetry_speeds: List[float] = []
    telemetry_airborne = 0
    telemetry_lat_contact = 0
    sample_frames: List[tuple[np.ndarray, str]] = []

    for h5_path in hdf5_files:
        with h5py.File(h5_path, "r") as f:
            n = int(f.attrs.get("num_steps", 0))
            if n <= 0:
                raise ValueError(f"{h5_path} has invalid num_steps={n}")
            policy_counts[str(f.attrs.get("policy_name", "unknown"))] += 1
            has_telemetry = "frame_0_state" in f
            if has_telemetry:
                telemetry_episodes += 1

            # Spot-check first, middle, last frames for shape/dtype
            for idx in sorted({0, n // 2, n - 1}):
                frame = f[f"frame_{idx}_x"][:]
                if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                    raise ValueError(f"Bad frame {idx} in {h5_path}: {frame.dtype} {frame.shape}")

            for i in range(n):
                y = f[f"frame_{i}_y"][:]
                if y.shape != (NUM_ACTIONS,):
                    raise ValueError(f"Bad action {i} in {h5_path}: expected ({NUM_ACTIONS},), got {y.shape}")
                act = TrackmaniaAction.from_vector(y)
                control_totals += (y[:NUM_CONTROLS] > 0.5).astype(np.int64)
                gravity_vals.append(act.gravity_scale)
                speed_vals.append(act.speed_scale)
                if abs(act.gravity_scale - 1.0) < 1e-3 and abs(act.speed_scale - 1.0) < 1e-3:
                    nominal_frames += 1
                combo_counts[act.control_label()] += 1

                if has_telemetry:
                    st = f[f"frame_{i}_state"][:]
                    if st.shape != (NUM_STATE_FEATURES,) or not np.all(np.isfinite(st)):
                        raise ValueError(
                            f"Bad telemetry state {i} in {h5_path}: expected finite ({NUM_STATE_FEATURES},), got {st.shape}"
                        )
                    telemetry_speeds.append(float(st[STATE_INDEX["speed"]]))
                    if st[STATE_INDEX["airborne"]] > 0.5:
                        telemetry_airborne += 1
                    if st[STATE_INDEX["has_lateral_contact"]] > 0.5:
                        telemetry_lat_contact += 1

                if len(sample_frames) < 16 and i % max(1, n // 4) == 0:
                    sample_frames.append((f[f"frame_{i}_x"][:], act.label()))

            total_frames += n

    # Verify low_res train & test splits
    split_stats: Dict[str, Dict[str, int]] = {}
    for split in ("train", "test"):
        split_dir = low_res_dir / split
        info_path = split_dir / "info.pt"
        if not info_path.is_file():
            raise FileNotFoundError(f"Missing {info_path}")
        info = torch.load(info_path, weights_only=False)
        n_eps = int(info["num_episodes"])
        n_steps = int(info["num_steps"])
        split_stats[split] = {"episodes": n_eps, "steps": n_steps}

        for ep_id in range(n_eps):
            ep_path = diamond_episode_path(split_dir, ep_id)
            if not ep_path.is_file():
                raise FileNotFoundError(f"Missing low_res episode file: {ep_path}")
            ep = torch.load(ep_path, weights_only=False)
            obs = ep["obs"]
            act = ep["act"]
            if obs.dtype != torch.uint8 or obs.ndim != 4 or obs.shape[1] != 3:
                raise ValueError(f"Bad low_res obs in {ep_path}: {obs.dtype} {obs.shape}")
            if act.shape[0] != obs.shape[0] or act.shape[1] != NUM_ACTIONS:
                raise ValueError(f"Bad low_res act in {ep_path}: {act.shape}")
            ref_path = full_res_dir / ep["info"]["original_file_id"]
            if not ref_path.is_file():
                raise FileNotFoundError(f"Broken original_file_id pointer: {ref_path}")

    hours = (total_frames * step_period_ms) / 3_600_000.0
    action_rates = {name: float(cnt / max(1, total_frames)) for name, cnt in zip(CONTROL_NAMES, control_totals)}
    g_arr = np.asarray(gravity_vals, dtype=np.float32)
    v_arr = np.asarray(speed_vals, dtype=np.float32)
    physics_stats = {
        "nominal_fraction": round(float(nominal_frames / max(1, total_frames)), 4),
        "gravity_scale": {
            "min": round(float(g_arr.min()), 2),
            "mean": round(float(g_arr.mean()), 2),
            "max": round(float(g_arr.max()), 2),
        },
        "speed_scale": {
            "min": round(float(v_arr.min()), 2),
            "mean": round(float(v_arr.mean()), 2),
            "max": round(float(v_arr.max()), 2),
        },
    }

    warnings: List[str] = []
    if action_rates["brake"] < 0.05:
        warnings.append("Low brake/reverse coverage (<5%): increase crash_and_reverse or noisy_replay weight.")
    if action_rates["left"] < 0.10 or action_rates["right"] < 0.10:
        warnings.append("Asymmetric or low steering coverage (<10% left or right).")

    if contact_sheet_out is not None and sample_frames:
        _save_contact_sheet(sample_frames, contact_sheet_out)

    telemetry_stats: Optional[Dict[str, object]] = None
    if telemetry_speeds:
        s_arr = np.asarray(telemetry_speeds, dtype=np.float32)
        telemetry_stats = {
            "episodes_with_telemetry": telemetry_episodes,
            "num_features": NUM_STATE_FEATURES,
            "speed_mps": {
                "min": round(float(s_arr.min()), 2),
                "mean": round(float(s_arr.mean()), 2),
                "max": round(float(s_arr.max()), 2),
            },
            "airborne_fraction": round(float(telemetry_airborne / len(telemetry_speeds)), 4),
            "lateral_contact_fraction": round(float(telemetry_lat_contact / len(telemetry_speeds)), 4),
        }

    report = {
        "full_res_episodes": len(hdf5_files),
        "total_frames": total_frames,
        "approx_hours": round(hours, 3),
        "splits": split_stats,
        "policy_counts": dict(policy_counts),
        "action_rates": {k: round(v, 4) for k, v in action_rates.items()},
        "physics_stats": physics_stats,
        "telemetry_stats": telemetry_stats,
        "top_action_combos": combo_counts.most_common(6),
        "warnings": warnings,
    }
    print("=== DIAMOND Trackmania Dataset Verification ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return report


def _save_contact_sheet(samples: List[tuple[np.ndarray, str]], out_path: Path) -> None:
    cols = 4
    rows = (len(samples) + cols - 1) // cols
    h, w = samples[0][0].shape[:2]
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for idx, (bgr, label) in enumerate(samples):
        r, c = divmod(idx, cols)
        tile = bgr.copy()
        cv2.rectangle(tile, (0, 0), (w, 22), (0, 0, 0), -1)
        cv2.putText(tile, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify DIAMOND Trackmania dataset integrity and action coverage.")
    p.add_argument("--dataset-dir", type=Path, required=True, help="Root directory containing full_res/ and low_res/")
    p.add_argument("--contact-sheet", type=Path, default=None, help="Optional path to save sample PNG grid")
    p.add_argument("--step-period-ms", type=int, default=60, help="Frame step period in ms (default 60ms = 16.67 Hz)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    verify_diamond_dataset(args.dataset_dir, contact_sheet_out=args.contact_sheet, step_period_ms=args.step_period_ms)


if __name__ == "__main__":
    main()
