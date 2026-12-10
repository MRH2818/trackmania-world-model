"""Auto-activates LocalMetricLogger in all Python processes (including DDP workers)
when `TM_LOCAL_LOG_DIR` is set in the environment.
"""

from __future__ import annotations

import os
from pathlib import Path

_log_dir = os.environ.get("TM_LOCAL_LOG_DIR", "").strip()
if _log_dir:
    try:
        from local_logger import install_wandb_shim

        install_wandb_shim(Path(_log_dir))
    except Exception as _exc:
        print(f"[local_logger] Warning: failed to install TensorBoard/JSONL shim: {_exc}", flush=True)
