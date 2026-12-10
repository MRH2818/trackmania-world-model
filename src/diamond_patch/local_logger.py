"""Drop-in local logger for DIAMOND that replaces Weights & Biases (W&B).

When `TM_LOCAL_LOG_DIR` is set in the environment, `sitecustomize.py` activates this
module automatically in both parent and DDP-spawned worker processes. It intercepts
`wandb.init`, `wandb.log`, and `wandb.finish` calls and writes:
  - TensorBoard event files  -> <TM_LOCAL_LOG_DIR>/tb/
  - Structured JSONL metrics -> <TM_LOCAL_LOG_DIR>/metrics.jsonl
  - Sample images (PNG)      -> <TM_LOCAL_LOG_DIR>/samples/
  - Compact stdout progress  -> visible in `modal app logs`
"""

from __future__ import annotations

import json
import numbers
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional

import numpy as np

try:
    from PIL import Image as PILImage
except Exception:  # pragma: no cover
    PILImage = None  # type: ignore[assignment]

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None  # type: ignore[assignment]


class LocalMetricLogger:
    """Thread/rank-safe TensorBoard + JSONL + PNG logger."""

    def __init__(self, log_dir: Path, stdout_interval_sec: float = 30.0) -> None:
        self.log_dir = Path(log_dir)
        self.tb_dir = self.log_dir / "tb"
        self.samples_dir = self.log_dir / "samples"
        self.jsonl_path = self.log_dir / "metrics.jsonl"
        self.stdout_interval_sec = stdout_interval_sec

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)

        self._writer = SummaryWriter(log_dir=str(self.tb_dir)) if SummaryWriter is not None else None
        self._step = 0
        self._start_time = time.time()
        self._last_stdout_time = 0.0

    def _is_rank_zero(self) -> bool:
        return os.environ.get("RANK", "0") == "0" and os.environ.get("LOCAL_RANK", "0") == "0"

    def log(self, data: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self._is_rank_zero() or not isinstance(data, dict):
            return

        if step is not None:
            self._step = int(step)
        else:
            self._step += 1

        scalars: Dict[str, float] = {}
        for key, val in data.items():
            scalar = self._to_scalar(val)
            if scalar is not None:
                scalars[key] = scalar
                if self._writer is not None:
                    self._writer.add_scalar(key, scalar, global_step=self._step)
                continue

            img_arr = self._to_image_uint8_hwc(val)
            if img_arr is not None:
                self._save_image(key, img_arr, self._step)

        if scalars:
            record = {
                "step": self._step,
                "wall_time": round(time.time(), 2),
                "elapsed_s": round(time.time() - self._start_time, 1),
                "metrics": scalars,
            }
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

            now = time.time()
            if now - self._last_stdout_time >= self.stdout_interval_sec:
                self._last_stdout_time = now
                preview = ", ".join(f"{k}={v:.4g}" for k, v in list(scalars.items())[:6])
                print(
                    f"[metrics] step={self._step} elapsed={record['elapsed_s']}s | {preview}",
                    flush=True,
                )

        if self._writer is not None:
            self._writer.flush()

    def _save_image(self, key: str, img_hwc: np.ndarray, step: int) -> None:
        safe_key = key.replace("/", "_").replace(" ", "_")
        if self._writer is not None:
            self._writer.add_image(key, img_hwc, global_step=step, dataformats="HWC")
        if PILImage is not None:
            out_path = self.samples_dir / f"step_{step:07d}_{safe_key}.png"
            PILImage.fromarray(img_hwc).save(out_path)

    @staticmethod
    def _to_scalar(val: Any) -> Optional[float]:
        if isinstance(val, bool):
            return float(int(val))
        if isinstance(val, numbers.Real):
            f = float(val)
            return f if np.isfinite(f) else None
        # PyTorch / NumPy 0-d scalar
        if hasattr(val, "item") and callable(val.item):
            try:
                shape = getattr(val, "shape", ())
                if shape == () or (len(shape) == 1 and shape[0] == 1):
                    f = float(val.item())
                    return f if np.isfinite(f) else None
            except Exception:
                return None
        return None

    @staticmethod
    def _to_image_uint8_hwc(val: Any) -> Optional[np.ndarray]:
        # Handle wandb.Image objects (carry `.image` as a PIL Image or ndarray)
        img = getattr(val, "image", None)
        if img is None:
            return None
        try:
            arr = np.asarray(img)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            if arr.ndim == 3 and arr.shape[2] in (3, 4):
                if arr.dtype != np.uint8:
                    if arr.max() <= 1.0:
                        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                    else:
                        arr = np.clip(arr, 0, 255).astype(np.uint8)
                return arr[:, :, :3]
        except Exception:
            return None
        return None

    def close(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()


_INSTALLED = False
_LOGGER: Optional[LocalMetricLogger] = None


def install_wandb_shim(log_dir: Path) -> LocalMetricLogger:
    """Monkey-patch `wandb` so all DIAMOND `wandb.log()` calls write locally instead."""
    global _INSTALLED, _LOGGER
    if _INSTALLED and _LOGGER is not None:
        return _LOGGER

    _LOGGER = LocalMetricLogger(log_dir=log_dir)

    try:
        import wandb  # type: ignore[import-not-found]
    except Exception:
        _INSTALLED = True
        return _LOGGER

    orig_init = wandb.init
    orig_log = wandb.log
    orig_finish = wandb.finish

    def _patched_init(*args: Any, **kwargs: Any) -> Any:
        # Force wandb itself into disabled mode so it never makes network requests
        kwargs["mode"] = "disabled"
        run = orig_init(*args, **kwargs)
        if run is not None and hasattr(run, "log"):
            orig_run_log = run.log

            def _patched_run_log(data: Dict[str, Any], *r_args: Any, **r_kwargs: Any) -> Any:
                step = r_kwargs.get("step", r_args[0] if r_args else None)
                if _LOGGER is not None:
                    _LOGGER.log(data, step=step)
                return orig_run_log(data, *r_args, **r_kwargs)

            run.log = _patched_run_log  # type: ignore[method-assign]
        return run

    def _patched_log(data: Dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        step = kwargs.get("step", args[0] if args else None)
        if _LOGGER is not None:
            _LOGGER.log(data, step=step)
        return orig_log(data, *args, **kwargs)

    def _patched_finish(*args: Any, **kwargs: Any) -> Any:
        if _LOGGER is not None:
            _LOGGER.close()
        return orig_finish(*args, **kwargs)

    wandb.init = _patched_init
    wandb.log = _patched_log
    wandb.finish = _patched_finish
    _INSTALLED = True
    return _LOGGER
