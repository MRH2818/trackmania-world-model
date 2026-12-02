"""Ground-truth physics telemetry schema and TMInterface SimStateData parser.

Logged into each HDF5 episode alongside DIAMOND's `frame_{i}_x` and `frame_{i}_y`
as `frame_{i}_state` (float32, shape (20,)). DIAMOND ignores `frame_{i}_state`,
while mechanistic interpretability pipelines (linear probes, SAEs, GRU/RSSM
latent evaluation) can read exact simulator physics labels directly from the
same HDF5 files.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Dict, Tuple

import numpy as np

# Ordered telemetry feature names stored in HDF5 attr `state_names`
STATE_NAMES: Tuple[str, ...] = (
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "speed",
    "yaw",
    "pitch",
    "roll",
    "ang_vel_x",
    "ang_vel_y",
    "ang_vel_z",
    "rpm",
    "gear",
    "is_sliding",
    "has_lateral_contact",
    "wheel_ground_contacts",
    "airborne",
    "race_time_s",
)
NUM_STATE_FEATURES: int = len(STATE_NAMES)
STATE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(STATE_NAMES)}

# TMInterface SimStateData flag bits (donadigo/TMInterfaceClientPython constants.py)
SIM_HAS_TIMERS = 0x1
SIM_HAS_DYNA = 0x2
SIM_HAS_SCENE_MOBIL = 0x4
SIM_HAS_SIMULATION_WHEELS = 0x8

# Exact verified byte offsets inside TMInterface SimStateData payload:
#   version (4) + context_mode (4) + flags (4) + timers (53*4 = 212) -> dyna @ 224
_OFF_FLAGS = 8
_OFF_DYNA = 224
#   HmsDynaStruct: previous_state @ +268 (180 B), current_state @ +448 (180 B)
_OFF_DYNA_CUR = _OFF_DYNA + 268 + 180  # 672
_OFF_QUAT = _OFF_DYNA_CUR + 0          # 4 floats
_OFF_POS = _OFF_DYNA_CUR + 52          # 3 floats
_OFF_LIN_VEL = _OFF_DYNA_CUR + 64      # 3 floats
_OFF_ANG_VEL = _OFF_DYNA_CUR + 88      # 3 floats

#   dyna size = 1424 -> scene_mobil @ 1648
_OFF_SCENE_MOBIL = _OFF_DYNA + 1424    # 1648
#   Engine @ scene_mobil + 1436: actual_rpm @ +28 (float), gear @ +44 (int32)
_OFF_RPM = _OFF_SCENE_MOBIL + 1436 + 28
_OFF_GEAR = _OFF_SCENE_MOBIL + 1436 + 44
_OFF_HAS_LAT_CONTACT = _OFF_SCENE_MOBIL + 1500
_OFF_IS_SLIDING = _OFF_SCENE_MOBIL + 1576

#   scene_mobil size = 2168 -> simulation_wheels @ 3816 (4 wheels * 764 B each)
_OFF_WHEELS = _OFF_SCENE_MOBIL + 2168  # 3816
_WHEEL_STRIDE = 764
#   RealTimeState @ wheel + 180: has_ground_contact @ +112 (int32 bool)
_OFF_WHEEL_GROUND_CONTACT = 180 + 112

_EPS = 1e-5


def quat_to_yaw_pitch_roll(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    """Convert TMNF quaternion (x, y, z, w) to (yaw, pitch, roll) in radians."""
    t0 = qz * qy + qw * qx
    if abs(t0 + 0.5) < _EPS or t0 + 0.5 <= 0.0:
        yaw = math.atan2(qy, qx)
        return (2.0 * yaw, -math.pi / 2.0, 0.0)
    if abs(t0 - 0.5) < _EPS or t0 - 0.5 >= 0.0:
        yaw = math.atan2(qy, qx)
        return (-2.0 * yaw, math.pi / 2.0, 0.0)

    yaw = math.atan2(2.0 * (qz * qx - qw * qy), 1.0 - 2.0 * (qw * qw + qz * qz))
    roll = math.asin(max(-1.0, min(1.0, 2.0 * t0)))
    pitch = math.atan2(2.0 * (qx * qy - qz * qw), 1.0 - 2.0 * (qy * qy + qw * qw))
    return (float(yaw), float(pitch), float(roll))


@dataclass(frozen=True)
class TelemetryState:
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = 0.0
    vel_x: float = 0.0
    vel_y: float = 0.0
    vel_z: float = 0.0
    speed: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    ang_vel_x: float = 0.0
    ang_vel_y: float = 0.0
    ang_vel_z: float = 0.0
    rpm: float = 0.0
    gear: float = 0.0
    is_sliding: float = 0.0
    has_lateral_contact: float = 0.0
    wheel_ground_contacts: float = 4.0
    airborne: float = 0.0
    race_time_s: float = 0.0

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.pos_x,
                self.pos_y,
                self.pos_z,
                self.vel_x,
                self.vel_y,
                self.vel_z,
                self.speed,
                self.yaw,
                self.pitch,
                self.roll,
                self.ang_vel_x,
                self.ang_vel_y,
                self.ang_vel_z,
                self.rpm,
                self.gear,
                self.is_sliding,
                self.has_lateral_contact,
                self.wheel_ground_contacts,
                self.airborne,
                self.race_time_s,
            ],
            dtype=np.float32,
        )

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "TelemetryState":
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] != NUM_STATE_FEATURES:
            raise ValueError(f"Expected {NUM_STATE_FEATURES} telemetry features, got {arr.shape[0]}")
        return cls(*(float(x) for x in arr))


def parse_sim_state_bytes(raw: bytes, race_time_ms: int = 0) -> TelemetryState:
    """Parse a raw TMInterface C_GET_SIMULATION_STATE buffer into a TelemetryState.

    Uses verified byte offsets from TMInterface's SimStateData struct so no external
    `tminterface` package is required at collection time.
    """
    n = len(raw)
    if n < _OFF_FLAGS + 4:
        return TelemetryState(race_time_s=float(race_time_ms) / 1000.0)

    flags = struct.unpack_from("<I", raw, _OFF_FLAGS)[0]

    pos_x = pos_y = pos_z = 0.0
    vel_x = vel_y = vel_z = speed = 0.0
    yaw = pitch = roll = 0.0
    ang_x = ang_y = ang_z = 0.0

    if (flags & SIM_HAS_DYNA) and n >= _OFF_ANG_VEL + 12:
        qx, qy, qz, qw = struct.unpack_from("<4f", raw, _OFF_QUAT)
        yaw, pitch, roll = quat_to_yaw_pitch_roll(qx, qy, qz, qw)
        pos_x, pos_y, pos_z = struct.unpack_from("<3f", raw, _OFF_POS)
        vel_x, vel_y, vel_z = struct.unpack_from("<3f", raw, _OFF_LIN_VEL)
        ang_x, ang_y, ang_z = struct.unpack_from("<3f", raw, _OFF_ANG_VEL)
        speed = float(math.sqrt(vel_x * vel_x + vel_y * vel_y + vel_z * vel_z))

    rpm = 0.0
    gear = 0.0
    is_sliding = 0.0
    has_lat_contact = 0.0
    if (flags & SIM_HAS_SCENE_MOBIL) and n >= _OFF_IS_SLIDING + 4:
        rpm = float(struct.unpack_from("<f", raw, _OFF_RPM)[0])
        gear = float(struct.unpack_from("<i", raw, _OFF_GEAR)[0])
        has_lat_contact = 1.0 if struct.unpack_from("<I", raw, _OFF_HAS_LAT_CONTACT)[0] != 0 else 0.0
        is_sliding = 1.0 if struct.unpack_from("<I", raw, _OFF_IS_SLIDING)[0] != 0 else 0.0

    wheel_contacts = 0
    if (flags & SIM_HAS_SIMULATION_WHEELS) and n >= _OFF_WHEELS + 4 * _WHEEL_STRIDE:
        for w_idx in range(4):
            off = _OFF_WHEELS + w_idx * _WHEEL_STRIDE + _OFF_WHEEL_GROUND_CONTACT
            if struct.unpack_from("<I", raw, off)[0] != 0:
                wheel_contacts += 1
        airborne = 1.0 if wheel_contacts == 0 else 0.0
    else:
        wheel_contacts = 4
        airborne = 0.0

    return TelemetryState(
        pos_x=float(pos_x),
        pos_y=float(pos_y),
        pos_z=float(pos_z),
        vel_x=float(vel_x),
        vel_y=float(vel_y),
        vel_z=float(vel_z),
        speed=speed,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        ang_vel_x=float(ang_x),
        ang_vel_y=float(ang_y),
        ang_vel_z=float(ang_z),
        rpm=rpm,
        gear=gear,
        is_sliding=is_sliding,
        has_lateral_contact=has_lat_contact,
        wheel_ground_contacts=float(wheel_contacts),
        airborne=airborne,
        race_time_s=float(race_time_ms) / 1000.0,
    )
