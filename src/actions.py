"""Action space definitions for Trackmania -> DIAMOND world model.

Uses a 4-dim binary multi-hot vector: [gas, brake, left, right].
This mirrors DIAMOND CS:GO's multi-hot keyboard vector so it drops cleanly into
DIAMOND's csgo branch with `num_actions: 4`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

ACTION_NAMES: Tuple[str, ...] = ("gas", "brake", "left", "right")
NUM_ACTIONS: int = len(ACTION_NAMES)

# 12 canonical Trackmania keyboard combinations (same 12-action set used in Linesight)
DISCRETE_PRESETS: List[Tuple[int, int, int, int]] = [
    (0, 0, 0, 0),  # 0: coast
    (1, 0, 0, 0),  # 1: gas
    (0, 1, 0, 0),  # 2: brake / reverse
    (0, 0, 1, 0),  # 3: left
    (0, 0, 0, 1),  # 4: right
    (1, 0, 1, 0),  # 5: gas + left
    (1, 0, 0, 1),  # 6: gas + right
    (0, 1, 1, 0),  # 7: brake + left
    (0, 1, 0, 1),  # 8: brake + right
    (1, 1, 0, 0),  # 9: gas + brake (drift/neoslide)
    (1, 1, 1, 0),  # 10: gas + brake + left
    (1, 1, 0, 1),  # 11: gas + brake + right
]


@dataclass(frozen=True)
class TrackmaniaAction:
    gas: bool = False
    brake: bool = False
    left: bool = False
    right: bool = False

    def __post_init__(self) -> None:
        # Cancel simultaneous left+right (neutral steering in TMNF)
        if self.left and self.right:
            object.__setattr__(self, "left", False)
            object.__setattr__(self, "right", False)

    def to_vector(self) -> np.ndarray:
        """Return float32 multi-hot vector [gas, brake, left, right] for DIAMOND HDF5."""
        return np.array(
            [int(self.gas), int(self.brake), int(self.left), int(self.right)],
            dtype=np.float32,
        )

    def to_tmi_kwargs(self) -> Dict[str, bool]:
        """Return kwargs for TMInterface set_input_state(accelerate, brake, left, right)."""
        return {
            "accelerate": bool(self.gas),
            "brake": bool(self.brake),
            "left": bool(self.left),
            "right": bool(self.right),
        }

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "TrackmaniaAction":
        arr = np.asarray(vec).reshape(-1)
        if arr.shape[0] != NUM_ACTIONS:
            raise ValueError(f"Expected {NUM_ACTIONS}-dim action vector, got {arr.shape}")
        return cls(
            gas=bool(arr[0] > 0.5),
            brake=bool(arr[1] > 0.5),
            left=bool(arr[2] > 0.5),
            right=bool(arr[3] > 0.5),
        )

    @classmethod
    def from_preset_idx(cls, idx: int) -> "TrackmaniaAction":
        g, b, l, r = DISCRETE_PRESETS[idx]
        return cls(gas=bool(g), brake=bool(b), left=bool(l), right=bool(r))

    def label(self) -> str:
        active = [name for name, val in zip(ACTION_NAMES, (self.gas, self.brake, self.left, self.right)) if val]
        return "+".join(active) if active else "coast"
