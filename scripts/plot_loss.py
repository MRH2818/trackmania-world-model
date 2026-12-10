"""Download and plot DIAMOND training loss curves from Modal's metrics.jsonl."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 2:
        return values
    w = min(window, len(values))
    kernel = np.ones(w, dtype=np.float64) / float(w)
    # Pad front so output matches input length without edge drop
    padded = np.pad(values, (w - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def fetch_metrics_from_modal(volume: str, run_name: str, dest: Path) -> None:
    remote_path = f"/runs/{run_name}/metrics.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["modal", "volume", "get", volume, remote_path, str(dest), "--force"]
    print(f"Downloading {volume}:{remote_path} -> {dest} ...", flush=True)
    subprocess.run(cmd, check=True)


def load_metrics(jsonl_path: Path) -> Dict[str, Tuple[List[int], List[float]]]:
    series: Dict[str, Tuple[List[int], List[float]]] = defaultdict(lambda: ([], []))
    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            step = int(rec.get("step", idx))
            for key, val in rec.get("metrics", {}).items():
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(fval):
                    xs, ys = series[key]
                    xs.append(step)
                    ys.append(fval)
    return dict(series)


def _categorize_series(series: Dict[str, Tuple[List[int], List[float]]]) -> List[Tuple[str, Dict[str, Tuple[List[int], List[float]]]]]:
    den_losses: Dict[str, Tuple[List[int], List[float]]] = {}
    up_losses: Dict[str, Tuple[List[int], List[float]]] = {}
    other_losses: Dict[str, Tuple[List[int], List[float]]] = {}
    fallback: Dict[str, Tuple[List[int], List[float]]] = {}

    for key, xy in sorted(series.items()):
        lk = key.lower()
        is_loss = "loss" in lk or "mse" in lk or "l1" in lk or "nll" in lk
        if "denoiser" in lk and is_loss:
            den_losses[key] = xy
        elif "upsampler" in lk and is_loss:
            up_losses[key] = xy
        elif is_loss:
            other_losses[key] = xy
        else:
            fallback[key] = xy

    panels: List[Tuple[str, Dict[str, Tuple[List[int], List[float]]]]] = []
    if den_losses:
        panels.append(("Denoiser Loss", den_losses))
    if up_losses:
        panels.append(("Upsampler Loss", up_losses))
    if other_losses:
        panels.append(("Other Losses", other_losses))
    if not panels and fallback:
        panels.append(("Training Metrics", fallback))
    return panels


def plot_losses(
    series: Dict[str, Tuple[List[int], List[float]]],
    out_path: Path,
    run_name: str,
    smooth: int = 10,
) -> None:
    panels = _categorize_series(series)
    if not panels:
        raise ValueError("No numeric loss or metric series found in metrics.jsonl.")

    n_panels = len(panels)
    fig, axes = plt.subplots(n_panels, 1, figsize=(11, 4.2 * n_panels), squeeze=False)
    fig.suptitle(f"Trackmania DIAMOND Training Loss — {run_name}", fontsize=14, fontweight="bold")

    print(f"\n=== Loss Summary ({run_name}) ===")
    for row_idx, (title, group) in enumerate(panels):
        ax = axes[row_idx, 0]
        for key, (xs, ys) in group.items():
            x_arr = np.asarray(xs, dtype=np.int64)
            y_arr = np.asarray(ys, dtype=np.float64)
            order = np.argsort(x_arr, kind="stable")
            x_arr = x_arr[order]
            y_arr = y_arr[order]
            trend = _moving_average(y_arr, smooth)

            line_raw, = ax.plot(x_arr, y_arr, alpha=0.25, linewidth=1.0)
            color = line_raw.get_color()
            label = f"{key} (latest={y_arr[-1]:.4g}, min={y_arr.min():.4g})"
            ax.plot(x_arr, trend, color=color, linewidth=2.0, label=label)

            print(
                f"  {key}: points={len(y_arr)}, start={y_arr[0]:.4g}, "
                f"min={y_arr.min():.4g}, latest={y_arr[-1]:.4g}"
            )

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Logged Step")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved loss curve plot to: {out_path}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download and plot DIAMOND loss curves from Modal.")
    p.add_argument("--run-name", type=str, default="a01_proto", help="Modal run name under /runs/<run-name>")
    p.add_argument("--volume", type=str, default="trackmania-diamond-vol", help="Modal volume name")
    p.add_argument("--input", type=Path, default=None, help="Local metrics.jsonl path")
    p.add_argument("--out", type=Path, default=None, help="Output PNG path")
    p.add_argument("--fetch", action="store_true", help="Force re-download metrics.jsonl from Modal volume")
    p.add_argument("--smooth", type=int, default=10, help="Moving-average smoothing window")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    jsonl_path = args.input or Path(f"metrics_{args.run_name}.jsonl")
    out_path = args.out or Path(f"loss_curve_{args.run_name}.png")

    if args.fetch or not jsonl_path.exists():
        fetch_metrics_from_modal(volume=args.volume, run_name=args.run_name, dest=jsonl_path)

    series = load_metrics(jsonl_path)
    plot_losses(series, out_path=out_path, run_name=args.run_name, smooth=args.smooth)


if __name__ == "__main__":
    main()
