"""Physics-conditioned action space for Trackmania -> DIAMOND world model.

Uses a 6-dim float32 vector:
    [gas, brake, left, right, gravity_scale, speed_scale]

- gas, brake, left, right : binary {0.0, 1.0}
- gravity_scale           : scalar in [0.4, 2.0] (1.0 = normal TMNF gravity)
- speed_scale             : scalar in [0.6, 1.5] (1.0 = normal TMNF speed/drag)

By conditioning DIAMOND directly on (gravity_scale, speed_scale) via `num_actions: 6`,
we can vary physics during data collection without causing ambiguous/blurry predictions,
and players can adjust gravity & speed live inside the trained world model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

CONTROL_NAMES: Tuple[str, ...] = ("gas", "brake", "left", "right")
PHYSICS_NAMES: Tuple[str, ...] = ("gravity_scale", "speed_scale")
ACTION_NAMES: Tuple[str, ...] = CONTROL_NAMES + PHYSICS_NAMES
NUM_CONTROLS: int = len(CONTROL_NAMES)
NUM_ACTIONS: int = len(ACTION_NAMES)

DEFAULT_GRAVITY_SCALE: float = 1.0
DEFAULT_SPEED_SCALE: float = 1.0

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
class PhysicsProfile:
    gravity_scale: float = DEFAULT_GRAVITY_SCALE
    speed_scale: float = DEFAULT_SPEED_SCALE

    @property
    def is_nominal(self) -> bool:
        return abs(self.gravity_scale - 1.0) < 1e-3 and abs(self.speed_scale - 1.0) < 1e-3


@dataclass(frozen=True)
class TrackmaniaAction:
    gas: bool = False
    brake: bool = False
    left: bool = False
    right: bool = False
    gravity_scale: float = DEFAULT_GRAVITY_SCALE
    speed_scale: float = DEFAULT_SPEED_SCALE

    def __post_init__(self) -> None:
        # Cancel simultaneous left+right (neutral steering in TMNF)
        if self.left and self.right:
            object.__setattr__(self, "left", False)
            object.__setattr__(self, "right", False)

    def with_physics(self, physics: PhysicsProfile) -> "TrackmaniaAction":
        return TrackmaniaAction(
            gas=self.gas,
            brake=self.brake,
            left=self.left,
            right=self.right,
            gravity_scale=physics.gravity_scale,
            speed_scale=physics.speed_scale,
        )

    def to_vector(self) -> np.ndarray:
        """Return float32 6-dim vector [gas, brake, left, right, gravity_scale, speed_scale]."""
        return np.array(
            [
                float(int(self.gas)),
                float(int(self.brake)),
                float(int(self.left)),
                float(int(self.right)),
                float(self.gravity_scale),
                float(self.speed_scale),
            ],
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
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] not in (NUM_CONTROLS, NUM_ACTIONS):
            raise ValueError(f"Expected {NUM_CONTROLS} or {NUM_ACTIONS}-dim action vector, got {arr.shape}")
        gravity = float(arr[4]) if arr.shape[0] == NUM_ACTIONS else DEFAULT_GRAVITY_SCALE
        speed = float(arr[5]) if arr.shape[0] == NUM_ACTIONS else DEFAULT_SPEED_SCALE
        return cls(
            gas=bool(arr[0] > 0.5),
            brake=bool(arr[1] > 0.5),
            left=bool(arr[2] > 0.5),
            right=bool(arr[3] > 0.5),
            gravity_scale=gravity,
            speed_scale=speed,
        )

    @classmethod
    def from_preset_idx(
        cls,
        idx: int,
        physics: PhysicsProfile = PhysicsProfile(),
    ) -> "TrackmaniaAction":
        g, b, l, r = DISCRETE_PRESETS[idx]
        return cls(
            gas=bool(g),
            brake=bool(b),
            left=bool(l),
            right=bool(r),
            gravity_scale=physics.gravity_scale,
            speed_scale=physics.speed_scale,
        )

    def control_label(self) -> str:
        active = [
            name
            for name, val in zip(CONTROL_NAMES, (self.gas, self.brake, self.left, self.right))
            if val
        ]
        return "+".join(active) if active else "coast"

    def label(self) -> str:
        base = self.control_label()
        if abs(self.gravity_scale - 1.0) > 1e-3 or abs(self.speed_scale - 1.0) > 1e-3:
            return f"{base} [g={self.gravity_scale:.2f},v={self.speed_scale:.2f}]"
        return base
