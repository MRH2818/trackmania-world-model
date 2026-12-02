"""Drop-in Trackmania keymap & action encoder for eloialonso/diamond (csgo branch).

Usage inside `eloialonso/diamond` (csgo branch):
  1. Copy `configs/diamond_trackmania.yaml` to `<diamond>/config/env/trackmania.yaml`
     and point `path_data_low_res` and `path_data_full_res` to your built dataset.
  2. Wire `encode_trackmania_keys` into `src/game/keymap.py` / `src/envs/world_model_env.py`
     so WASD and Arrow keys map to the 4-dim multi-hot vector [gas, brake, left, right].
"""

from __future__ import annotations

from typing import Iterable, List

import torch


def encode_trackmania_keys(pressed_key_names: Iterable[str], device: torch.device) -> torch.Tensor:
    """Encode pygame key names into DIAMOND's 4-dim [gas, brake, left, right] tensor."""
    keys = {k.lower() for k in pressed_key_names}
    gas = 1.0 if ("w" in keys or "up" in keys) else 0.0
    brake = 1.0 if ("s" in keys or "down" in keys) else 0.0
    left = 1.0 if ("a" in keys or "left" in keys) else 0.0
    right = 1.0 if ("d" in keys or "right" in keys) else 0.0
    if left and right:
        left = right = 0.0
    return torch.tensor([gas, brake, left, right], dtype=torch.float32, device=device)


def decode_trackmania_action(vec: torch.Tensor) -> List[str]:
    names = ("gas", "brake", "left", "right")
    arr = vec.detach().cpu().tolist()
    return [n for n, v in zip(names, arr) if v > 0.5]
