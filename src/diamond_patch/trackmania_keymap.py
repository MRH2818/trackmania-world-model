"""Drop-in Trackmania keymap & live physics controller for eloialonso/diamond (csgo branch).

Usage inside `eloialonso/diamond` (csgo branch):
  1. Copy `configs/diamond_trackmania.yaml` to `<diamond>/config/env/trackmania.yaml`
     (`num_actions: 6` for [gas, brake, left, right, gravity_scale, speed_scale]).
  2. Wire `encode_trackmania_keys` + `PhysicsControlState` into DIAMOND's interactive
     play loop so WASD/Arrows drive the car and `[`/`]`/`-`/`=`/`0` adjust physics live.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import torch


@dataclass
class PhysicsControlState:
    """Interactive live physics sliders controlled via keyboard hotkeys during DIAMOND play."""

    gravity_scale: float = 1.0
    speed_scale: float = 1.0
    gravity_bounds: tuple[float, float] = (0.4, 2.0)
    speed_bounds: tuple[float, float] = (0.6, 1.5)
    step: float = 0.1

    def handle_key(self, key_name: str) -> None:
        k = key_name.lower()
        if k == "[":
            self.gravity_scale = max(self.gravity_bounds[0], round(self.gravity_scale - self.step, 2))
        elif k == "]":
            self.gravity_scale = min(self.gravity_bounds[1], round(self.gravity_scale + self.step, 2))
        elif k == "-":
            self.speed_scale = max(self.speed_bounds[0], round(self.speed_scale - self.step, 2))
        elif k in ("=", "+"):
            self.speed_scale = min(self.speed_bounds[1], round(self.speed_scale + self.step, 2))
        elif k == "0":
            self.gravity_scale = 1.0
            self.speed_scale = 1.0


def encode_trackmania_keys(
    pressed_key_names: Iterable[str],
    device: torch.device,
    gravity_scale: float = 1.0,
    speed_scale: float = 1.0,
) -> torch.Tensor:
    """Encode pygame key names + physics scalars into DIAMOND's 6-dim action tensor."""
    keys = {k.lower() for k in pressed_key_names}
    gas = 1.0 if ("w" in keys or "up" in keys) else 0.0
    brake = 1.0 if ("s" in keys or "down" in keys) else 0.0
    left = 1.0 if ("a" in keys or "left" in keys) else 0.0
    right = 1.0 if ("d" in keys or "right" in keys) else 0.0
    if left and right:
        left = right = 0.0
    return torch.tensor(
        [gas, brake, left, right, float(gravity_scale), float(speed_scale)],
        dtype=torch.float32,
        device=device,
    )


def decode_trackmania_action(vec: torch.Tensor) -> List[str]:
    names = ("gas", "brake", "left", "right")
    arr = vec.detach().cpu().tolist()
    labels = [n for n, v in zip(names, arr[:4]) if v > 0.5]
    if len(arr) >= 6:
        labels.append(f"g={arr[4]:.2f}")
        labels.append(f"v={arr[5]:.2f}")
    return labels
