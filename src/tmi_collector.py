"""TMNF + TMInterface RGB+action data collector for DIAMOND world models.

Writes DIAMOND-compatible HDF5 episodes directly:
  - frame_{i}_x     : uint8 (H, W, 3) in BGR order (matches DIAMOND CSGOHdf5Dataset)
  - frame_{i}_y     : float32 (6,) [gas, brake, left, right, gravity_scale, speed_scale]
  - frame_{i}_state : float32 (20,) optional ground-truth physics telemetry (ignored by DIAMOND)

Backends:
  - tmi2 : TMInterface 2.1.4 socket protocol (Linesight Python_Link.as, Win & Linux)
  - tmi1 : TMInterface 1.4.3 Python client + mss window capture (Windows)
  - mock : Synthetic moving-road generator for testing the pipeline without TMNF
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from dataclasses import dataclass
from enum import IntEnum, auto
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import h5py
import numpy as np

from .actions import ACTION_NAMES, PhysicsProfile, TrackmaniaAction
from .policies import (
    BasePolicy,
    CleanReplayPolicy,
    CrashAndReversePolicy,
    MixedPolicyScheduler,
    NoisyReplayPolicy,
    StickyExplorerPolicy,
)
from .telemetry import NUM_STATE_FEATURES, STATE_NAMES, TelemetryState, parse_sim_state_bytes


class TMI2MessageType(IntEnum):
    """Socket message IDs matching Linesight's trackmania_rl/tmi_interaction/Python_Link.as."""

    SC_RUN_STEP_SYNC = auto()
    SC_CHECKPOINT_COUNT_CHANGED_SYNC = auto()
    SC_LAP_COUNT_CHANGED_SYNC = auto()
    SC_REQUESTED_FRAME_SYNC = auto()
    SC_ON_CONNECT_SYNC = auto()
    C_SET_SPEED = auto()
    C_REWIND_TO_STATE = auto()
    C_REWIND_TO_CURRENT_STATE = auto()
    C_GET_SIMULATION_STATE = auto()
    C_SET_INPUT_STATE = auto()
    C_GIVE_UP = auto()
    C_PREVENT_SIMULATION_FINISH = auto()
    C_SHUTDOWN = auto()
    C_EXECUTE_COMMAND = auto()
    C_SET_TIMEOUT = auto()
    C_RACE_FINISHED = auto()
    C_REQUEST_FRAME = auto()
    C_RESET_CAMERA = auto()
    C_SET_ON_STEP_PERIOD = auto()
    C_UNREQUEST_FRAME = auto()
    C_TOGGLE_INTERFACE = auto()
    C_IS_IN_MENUS = auto()
    C_GET_INPUTS = auto()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("TMInterface socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def write_episode_hdf5(
    out_path: Path,
    frames_bgr: List[np.ndarray],
    actions: List[np.ndarray],
    metadata: Dict[str, Any],
    states: Optional[List[np.ndarray]] = None,
    compression: Optional[str] = None,
) -> Path:
    """Atomically write an episode in DIAMOND CSGOHdf5Dataset format (+ optional telemetry)."""
    if len(frames_bgr) != len(actions):
        raise ValueError(f"Frame/action length mismatch: {len(frames_bgr)} vs {len(actions)}")
    if states is not None and len(states) != len(frames_bgr):
        raise ValueError(f"Frame/state length mismatch: {len(frames_bgr)} vs {len(states)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".hdf5.tmp")

    with h5py.File(tmp_path, "w") as f:
        for k, v in metadata.items():
            f.attrs[k] = v if isinstance(v, (int, float, str, bool)) else json.dumps(v)
        f.attrs["color_order"] = "BGR"
        f.attrs["action_names"] = ",".join(ACTION_NAMES)
        f.attrs["num_steps"] = len(frames_bgr)
        if states is not None:
            f.attrs["state_names"] = ",".join(STATE_NAMES)

        for i, (frame, act) in enumerate(zip(frames_bgr, actions)):
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Expected uint8 (H, W, 3) BGR frame, got {frame.dtype} {frame.shape}")
            f.create_dataset(f"frame_{i}_x", data=frame, dtype=np.uint8, compression=compression)
            f.create_dataset(f"frame_{i}_y", data=np.asarray(act, dtype=np.float32), dtype=np.float32)
            if states is not None:
                st = np.asarray(states[i], dtype=np.float32)
                if st.shape != (NUM_STATE_FEATURES,):
                    raise ValueError(
                        f"Expected telemetry state shape ({NUM_STATE_FEATURES},), got {st.shape}"
                    )
                f.create_dataset(f"frame_{i}_state", data=st, dtype=np.float32)

    tmp_path.replace(out_path)
    return out_path


@dataclass
class PhysicsVariationConfig:
    enabled: bool = True
    nominal_prob: float = 0.50
    gravity_range: Tuple[float, float] = (0.4, 2.0)
    speed_range: Tuple[float, float] = (0.6, 1.5)
    mid_episode_change_prob: float = 0.25


class PhysicsSampler:
    """Samples per-episode (and optional mid-episode) physics profiles for conditioning."""

    def __init__(self, cfg: PhysicsVariationConfig) -> None:
        self.cfg = cfg

    def sample_profile(self, rng: np.random.Generator, force_varied: bool = False) -> PhysicsProfile:
        if not self.cfg.enabled:
            return PhysicsProfile(1.0, 1.0)
        if not force_varied and rng.random() < self.cfg.nominal_prob:
            return PhysicsProfile(1.0, 1.0)
        g = float(np.round(rng.uniform(self.cfg.gravity_range[0], self.cfg.gravity_range[1]), 2))
        v = float(np.round(rng.uniform(self.cfg.speed_range[0], self.cfg.speed_range[1]), 2))
        return PhysicsProfile(gravity_scale=g, speed_scale=v)

    def sample_episode_schedule(
        self, episode_length: int, rng: np.random.Generator
    ) -> Tuple[PhysicsProfile, Optional[Tuple[int, PhysicsProfile]]]:
        """Return (initial_profile, optional (switch_step, next_profile))."""
        init_prof = self.sample_profile(rng)
        if (
            self.cfg.enabled
            and episode_length > 20
            and rng.random() < self.cfg.mid_episode_change_prob
        ):
            switch_step = int(rng.integers(episode_length // 5, (4 * episode_length) // 5))
            next_prof = self.sample_profile(rng, force_varied=init_prof.is_nominal)
            return init_prof, (switch_step, next_prof)
        return init_prof, None


@dataclass
class CollectorConfig:
    track_name: str = "A01-Race"
    output_dir: Path = Path("data/raw_hdf5")
    frame_height: int = 150
    frame_width: int = 280
    step_period_ms: int = 60
    episode_length: int = 1000
    num_episodes: int = 450
    tmi_backend: str = "tmi2"
    tmi_port: int = 8477
    tmi_server_name: str = "TMInterface0"
    game_speed: float = 3.0
    window_title: str = "TrackMania"
    replay_inputs_dir: Path = Path("tools/replays_txt")
    replay_perturb_prob: float = 0.35
    replay_noise_scale: float = 0.08
    policy_mix: Dict[str, float] = None  # type: ignore[assignment]
    physics_variation: Any = None
    record_telemetry: bool = True

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.replay_inputs_dir = Path(self.replay_inputs_dir)
        if self.policy_mix is None:
            self.policy_mix = {
                "sticky_explorer": 0.35,
                "noisy_replay": 0.45,
                "crash_and_reverse": 0.20,
            }
        if self.physics_variation is None:
            self.physics_variation = PhysicsVariationConfig()
        elif isinstance(self.physics_variation, dict):
            pv = dict(self.physics_variation)
            if "gravity_range" in pv:
                pv["gravity_range"] = tuple(pv["gravity_range"])
            if "speed_range" in pv:
                pv["speed_range"] = tuple(pv["speed_range"])
            self.physics_variation = PhysicsVariationConfig(**pv)


def load_config(path: Optional[Path]) -> CollectorConfig:
    if path is None:
        return CollectorConfig()
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return CollectorConfig(**raw)


def build_policy_scheduler(cfg: CollectorConfig) -> MixedPolicyScheduler:
    replay_files = sorted(cfg.replay_inputs_dir.glob("*.txt")) if cfg.replay_inputs_dir.is_dir() else []
    available: Dict[str, BasePolicy] = {
        "sticky_explorer": StickyExplorerPolicy(),
        "crash_and_reverse": CrashAndReversePolicy(),
        "clean_replay": CleanReplayPolicy(replay_paths=replay_files, step_period_ms=cfg.step_period_ms),
        "noisy_replay": NoisyReplayPolicy(
            replay_paths=replay_files,
            perturb_prob=cfg.replay_perturb_prob,
            step_noise_prob=cfg.replay_noise_scale,
            step_period_ms=cfg.step_period_ms,
        ),
    }
    weighted: List[Tuple[BasePolicy, float]] = []
    for name, weight in cfg.policy_mix.items():
        if weight > 0 and name in available:
            weighted.append((available[name], float(weight)))
    if not weighted:
        weighted = [(StickyExplorerPolicy(), 1.0)]
    return MixedPolicyScheduler(weighted)


class MockTMNFCollector:
    """Synthetic Trackmania-like renderer for end-to-end pipeline verification without TMNF."""

    def __init__(self, cfg: CollectorConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    def collect_episode(
        self,
        policy: BasePolicy,
        physics_init: PhysicsProfile = PhysicsProfile(),
        physics_switch: Optional[Tuple[int, PhysicsProfile]] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        h, w = self.cfg.frame_height, self.cfg.frame_width
        frames: List[np.ndarray] = []
        actions: List[np.ndarray] = []
        states: List[np.ndarray] = []
        car_x = 0.0
        speed = 0.0
        dist = 0.0
        current_physics = physics_init

        for step in range(self.cfg.episode_length):
            if physics_switch is not None and step == physics_switch[0]:
                current_physics = physics_switch[1]
            time_ms = step * self.cfg.step_period_ms
            act = policy.act(step, time_ms, self.rng).with_physics(current_physics)

            # Toy kinematics that visibly respond to both driving controls and physics scalars
            accel = (1.5 * current_physics.speed_scale if act.gas else 0.0) - (2.0 if act.brake else 0.0) - 0.05 * speed
            max_spd = 12.0 * current_physics.speed_scale
            speed = float(np.clip(speed + accel * 0.1, -3.0, max_spd))
            steer = (-1.0 if act.left else 0.0) + (1.0 if act.right else 0.0)
            prev_x = car_x
            car_x = float(np.clip(car_x + steer * 0.04 * (0.3 + abs(speed) * 0.1), -1.0, 1.0))
            dist += speed * 0.25

            frame = np.zeros((h, w, 3), dtype=np.uint8)
            # Subtle horizon shift with gravity_scale to reflect vertical suspension/airtime feel
            horizon = int(np.clip(h // 3 + (1.0 - current_physics.gravity_scale) * 6, h // 5, h // 2))
            # Sky (BGR)
            frame[:horizon, :, :] = (210, 150, 90)
            # Grass (BGR)
            frame[horizon:, :, :] = (45, 130, 50)
            # Perspective road strip
            center_x = int(w * (0.5 - 0.25 * car_x))
            for y in range(horizon, h):
                t = (y - horizon) / max(1, h - horizon)
                half_road = int((0.08 + 0.36 * t) * w)
                x0 = max(0, center_x - half_road)
                x1 = min(w, center_x + half_road)
                stripe = 15 if int((dist + 12.0 / (t + 0.15)) * 2) % 2 == 0 else 0
                frame[y, x0:x1] = (75 + stripe, 75 + stripe, 75 + stripe)
            # Car rectangle near bottom center (red in BGR)
            cw, ch = max(10, w // 12), max(8, h // 10)
            cx = w // 2
            cy = int(h * 0.82)
            frame[cy - ch // 2 : cy + ch // 2, cx - cw // 2 : cx + cw // 2] = (30, 40, 220)

            lat_vel = (car_x - prev_x) / max(1e-3, self.cfg.step_period_ms / 1000.0)
            hit_wall = 1.0 if abs(car_x) >= 0.999 else 0.0
            st = TelemetryState(
                pos_x=car_x * 10.0,
                pos_y=max(0.0, (1.0 - current_physics.gravity_scale) * 1.5),
                pos_z=dist,
                vel_x=lat_vel * 10.0,
                vel_y=0.0,
                vel_z=speed,
                speed=abs(speed),
                yaw=steer * 0.25,
                pitch=0.0,
                roll=0.0,
                ang_vel_x=0.0,
                ang_vel_y=steer * 0.5,
                ang_vel_z=0.0,
                rpm=1000.0 + abs(speed) * 600.0,
                gear=float(min(5, 1 + int(abs(speed) // 3.0))),
                is_sliding=1.0 if (act.brake and abs(steer) > 0 and abs(speed) > 2.0) else 0.0,
                has_lateral_contact=hit_wall,
                wheel_ground_contacts=4.0,
                airborne=0.0,
                race_time_s=float(time_ms) / 1000.0,
            )

            frames.append(frame)
            actions.append(act.to_vector())
            states.append(st.to_vector())

        return frames, actions, states


class TMI2SocketCollector:
    """Collects synchronized RGB frames + inputs via TMInterface 2.1.4 (Linesight Python_Link.as).

    Works on both Windows and Linux (Wine/Proton) and captures frames directly
    from TMNF's backbuffer (immune to window occlusion).
    """

    def __init__(self, cfg: CollectorConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.sock: Optional[socket.socket] = None

    def connect(
        self,
        host: str = "127.0.0.1",
        timeout_s: int = 15,
        wait_timeout_s: int = 15,
        auto_load_map: bool = False,
    ) -> None:
        deadline = time.time() + max(1, wait_timeout_s)
        sock: Optional[socket.socket] = None
        last_err: Optional[Exception] = None
        while time.time() < deadline:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(timeout_s)
                s.connect((host, self.cfg.tmi_port))
                sock = s
                break
            except OSError as exc:
                last_err = exc
                time.sleep(1.5)

        if sock is None:
            raise TimeoutError(
                f"Could not connect to TMInterface on {host}:{self.cfg.tmi_port} "
                f"within {wait_timeout_s}s: {last_err}"
            )

        self.sock = sock
        print(f"[tmi2] Connected to {host}:{self.cfg.tmi_port}, waiting for TMInterface handshake...", flush=True)

        # Wait for Python_Link.as OnConnect() -> SC_ON_CONNECT_SYNC (or an already-running SC_RUN_STEP_SYNC).
        # CRITICAL: Python_Link.as only executes HandleMessage() while blocked inside WaitForResponse(),
        # so we MUST send all setup commands BEFORE acknowledging SC_ON_CONNECT_SYNC!
        track_gbx = (
            self.cfg.track_name
            if self.cfg.track_name.lower().endswith(".gbx")
            else f"{self.cfg.track_name}.Challenge.Gbx"
        )
        self.sock.settimeout(30.0)
        handshake_deadline = time.time() + max(30, wait_timeout_s)
        synced = False
        while time.time() < handshake_deadline:
            try:
                first_msg = struct.unpack("i", _recv_exact(self.sock, 4))[0]
            except socket.timeout:
                continue

            if first_msg == TMI2MessageType.SC_ON_CONNECT_SYNC:
                self._send_u32(TMI2MessageType.C_SET_TIMEOUT, 60000)
                self._send_i32(TMI2MessageType.C_SET_ON_STEP_PERIOD, self.cfg.step_period_ms)
                self._send_f32(TMI2MessageType.C_SET_SPEED, self.cfg.game_speed)
                self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
                if auto_load_map:
                    print(f"[tmi2] Enabling skip_map_load_screens and sending `map {track_gbx}`...", flush=True)
                    self._execute_command("set skip_map_load_screens true")
                    self._execute_command(f"map {track_gbx}")
                self._send_cmd(TMI2MessageType.SC_ON_CONNECT_SYNC)
                synced = True
                break
            elif first_msg == TMI2MessageType.SC_RUN_STEP_SYNC:
                _recv_exact(self.sock, 4)
                self._send_u32(TMI2MessageType.C_SET_TIMEOUT, 60000)
                self._send_i32(TMI2MessageType.C_SET_ON_STEP_PERIOD, self.cfg.step_period_ms)
                self._send_f32(TMI2MessageType.C_SET_SPEED, self.cfg.game_speed)
                self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
                self._send_cmd(TMI2MessageType.SC_RUN_STEP_SYNC)
                synced = True
                break

        if not synced:
            raise TimeoutError(f"Connected to {host}:{self.cfg.tmi_port}, but never received TMInterface sync.")

        self.sock.settimeout(timeout_s)
        if auto_load_map:
            self._wait_for_map_ready(track_gbx, timeout_s=60.0)
            print(f"[tmi2] Track '{track_gbx}' is loaded and stepping!", flush=True)

    def _wait_for_map_ready(self, track_gbx: str, timeout_s: float = 60.0) -> None:
        """Pump TMInterface sync messages until the requested track is loaded and stepping."""
        assert self.sock is not None
        w, h = self.cfg.frame_width, self.cfg.frame_height
        expected_bytes = w * h * 4
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                msg_type = struct.unpack("i", _recv_exact(self.sock, 4))[0]
            except socket.timeout:
                continue

            if msg_type == TMI2MessageType.SC_ON_CONNECT_SYNC:
                self._execute_command(f"map {track_gbx}")
                self._send_cmd(TMI2MessageType.SC_ON_CONNECT_SYNC)
            elif msg_type == TMI2MessageType.SC_RUN_STEP_SYNC:
                _recv_exact(self.sock, 4)
                self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
                self._send_cmd(TMI2MessageType.SC_RUN_STEP_SYNC)
                return
            elif msg_type == TMI2MessageType.SC_REQUESTED_FRAME_SYNC:
                _recv_exact(self.sock, expected_bytes)
                self._send_cmd(TMI2MessageType.SC_REQUESTED_FRAME_SYNC)
            elif msg_type == TMI2MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC:
                _recv_exact(self.sock, 8)
                self._send_cmd(TMI2MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC)
            elif msg_type == TMI2MessageType.SC_LAP_COUNT_CHANGED_SYNC:
                _recv_exact(self.sock, 8)
                self._send_cmd(TMI2MessageType.SC_LAP_COUNT_CHANGED_SYNC)

        raise TimeoutError(f"Connected to TMInterface, but track '{track_gbx}' did not start stepping.")

    def close(self) -> None:
        if self.sock is not None:
            try:
                self._send_cmd(TMI2MessageType.C_SHUTDOWN)
            except OSError:
                pass
            self.sock.close()
            self.sock = None

    def _send_cmd(self, msg: TMI2MessageType) -> None:
        assert self.sock is not None
        self.sock.sendall(struct.pack("i", int(msg)))

    def _send_i32(self, msg: TMI2MessageType, val: int) -> None:
        assert self.sock is not None
        self.sock.sendall(struct.pack("ii", int(msg), int(val)))

    def _send_u32(self, msg: TMI2MessageType, val: int) -> None:
        assert self.sock is not None
        self.sock.sendall(struct.pack("iI", int(msg), int(val)))

    def _send_f32(self, msg: TMI2MessageType, val: float) -> None:
        assert self.sock is not None
        self.sock.sendall(struct.pack("if", int(msg), float(val)))

    def _request_frame(self) -> None:
        assert self.sock is not None
        self.sock.sendall(
            struct.pack("iii", int(TMI2MessageType.C_REQUEST_FRAME), self.cfg.frame_width, self.cfg.frame_height)
        )

    def _set_inputs(self, act: TrackmaniaAction) -> None:
        assert self.sock is not None
        self.sock.sendall(
            struct.pack(
                "i????",
                int(TMI2MessageType.C_SET_INPUT_STATE),
                act.left,
                act.right,
                act.gas,
                act.brake,
            )
        )

    def _execute_command(self, command: str) -> None:
        assert self.sock is not None
        encoded = command.encode("utf-8")
        self.sock.sendall(struct.pack("ii", int(TMI2MessageType.C_EXECUTE_COMMAND), len(encoded)) + encoded)

    def _set_physics(self, physics: PhysicsProfile) -> None:
        """Update tmi_plugins/Physics_Mod.as console variables inside TMInterface."""
        self._execute_command(f"set wm_gravity_scale {physics.gravity_scale:.3f}")
        self._execute_command(f"set wm_speed_scale {physics.speed_scale:.3f}")

    def _get_simulation_state(self, race_time_ms: int) -> TelemetryState:
        """Query TMInterface for the current SimStateData buffer and parse physics telemetry."""
        assert self.sock is not None
        self._send_cmd(TMI2MessageType.C_GET_SIMULATION_STATE)
        state_len = struct.unpack("i", _recv_exact(self.sock, 4))[0]
        raw_state = _recv_exact(self.sock, state_len) if state_len > 0 else b""
        return parse_sim_state_bytes(raw_state, race_time_ms=race_time_ms)

    def collect_episode(
        self,
        policy: BasePolicy,
        physics_init: PhysicsProfile = PhysicsProfile(),
        physics_switch: Optional[Tuple[int, PhysicsProfile]] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        assert self.sock is not None
        current_physics = physics_init
        episode_initialized = False
        frames: List[np.ndarray] = []
        actions: List[np.ndarray] = []
        states: List[np.ndarray] = []
        w, h = self.cfg.frame_width, self.cfg.frame_height
        expected_bytes = w * h * 4
        pending_action = TrackmaniaAction().with_physics(current_physics)
        pending_state = TelemetryState()
        step_idx = 0
        last_time_ms = -1
        stalled_race_ticks = 0
        num_finishes = 0
        self.last_episode_finishes = 0
        awaiting_reset = True
        reset_wait_ticks = 0
        use_10ms = bool(getattr(policy, "needs_10ms_ticks", False))
        tick_period_ms = 10 if use_10ms else self.cfg.step_period_ms
        neutral_action = TrackmaniaAction()

        while len(frames) < self.cfg.episode_length:
            try:
                msg_type = struct.unpack("i", _recv_exact(self.sock, 4))[0]
            except socket.timeout:
                if not episode_initialized:
                    continue
                raise

            if msg_type == TMI2MessageType.SC_RUN_STEP_SYNC:
                time_ms = struct.unpack("i", _recv_exact(self.sock, 4))[0]
                if not episode_initialized:
                    episode_initialized = True
                    reset_wait_ticks = 0
                    self._send_i32(TMI2MessageType.C_SET_ON_STEP_PERIOD, tick_period_ms)
                    self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
                    self._set_physics(current_physics)
                    self._set_inputs(neutral_action)
                    if time_ms < 0:
                        # Already in the 3-2-1 start countdown on the start block; no GiveUp needed.
                        awaiting_reset = False
                        last_time_ms = -1
                        stalled_race_ticks = 0
                    else:
                        awaiting_reset = True
                        self._send_cmd(TMI2MessageType.C_GIVE_UP)
                elif awaiting_reset and time_ms > 0:
                    # Wait for C_GIVE_UP to actually reset RaceTime into the countdown (<= 0)
                    # so stale RaceTime/inputs from the prior run never bleed into t=0.
                    self._set_inputs(neutral_action)
                    reset_wait_ticks += 1
                    if reset_wait_ticks % 3 == 0:
                        self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
                        self._send_cmd(TMI2MessageType.C_GIVE_UP)
                elif time_ms < 0:
                    if awaiting_reset:
                        awaiting_reset = False
                        reset_wait_ticks = 0
                        last_time_ms = -1
                        stalled_race_ticks = 0
                        self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
                    self._set_inputs(neutral_action)
                else:
                    if awaiting_reset:
                        awaiting_reset = False
                        reset_wait_ticks = 0
                        last_time_ms = -1
                        stalled_race_ticks = 0
                        self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
                    # When C_PREVENT_SIMULATION_FINISH is active and the car crosses the finish line,
                    # RaceTime stops advancing while TickTime keeps firing. Restart cleanly so replays loop!
                    if time_ms == last_time_ms and time_ms > 0:
                        stalled_race_ticks += 1
                    else:
                        stalled_race_ticks = 0
                    last_time_ms = time_ms

                    max_replay_ms = int(getattr(policy, "_max_replay_ms", 0))
                    clean_replay_overtime = (
                        policy.name == "clean_replay"
                        and max_replay_ms > 0
                        and time_ms > max_replay_ms + 2000
                    )

                    if stalled_race_ticks >= 3 or clean_replay_overtime:
                        if stalled_race_ticks >= 3:
                            num_finishes += 1
                        stalled_race_ticks = 0
                        last_time_ms = -1
                        awaiting_reset = True
                        reset_wait_ticks = 0
                        self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
                        self._set_inputs(neutral_action)
                        self._send_cmd(TMI2MessageType.C_GIVE_UP)
                        policy.reset(self.rng)
                    else:
                        if physics_switch is not None and step_idx == physics_switch[0]:
                            current_physics = physics_switch[1]
                            self._set_physics(current_physics)
                        act = policy.act(step_idx, time_ms, self.rng).with_physics(current_physics)
                        self._set_inputs(act)
                        if time_ms % self.cfg.step_period_ms == 0:
                            if self.cfg.record_telemetry:
                                pending_state = self._get_simulation_state(time_ms)
                            pending_action = act
                            # Python_Link.as resets next_frame_requested_H = -1 after each Render(),
                            # so we must request a fresh frame on every capture step!
                            self._request_frame()
                            step_idx += 1
                self._send_cmd(TMI2MessageType.SC_RUN_STEP_SYNC)

            elif msg_type == TMI2MessageType.SC_REQUESTED_FRAME_SYNC:
                raw = _recv_exact(self.sock, expected_bytes)
                rgba = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
                bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
                if step_idx > 0:
                    frames.append(bgr)
                    actions.append(pending_action.to_vector())
                    if self.cfg.record_telemetry:
                        states.append(pending_state.to_vector())
                self._send_cmd(TMI2MessageType.SC_REQUESTED_FRAME_SYNC)

            elif msg_type == TMI2MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC:
                current_cp, target_cp = struct.unpack("ii", _recv_exact(self.sock, 8))
                if target_cp > 0 and current_cp == target_cp:
                    # MUST call C_PREVENT_SIMULATION_FINISH inside OnCheckpointCountChanged
                    # when crossing the finish line, otherwise TMNF enters the post-race menu
                    # and stops calling OnRunStep.
                    num_finishes += 1
                    awaiting_reset = True
                    reset_wait_ticks = 0
                    self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
                    self._set_inputs(neutral_action)
                    self._send_cmd(TMI2MessageType.C_GIVE_UP)
                    policy.reset(self.rng)
                self._send_cmd(TMI2MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC)

            elif msg_type == TMI2MessageType.SC_LAP_COUNT_CHANGED_SYNC:
                _recv_exact(self.sock, 8)
                self._send_cmd(TMI2MessageType.SC_LAP_COUNT_CHANGED_SYNC)

            elif msg_type == TMI2MessageType.SC_ON_CONNECT_SYNC:
                self._send_cmd(TMI2MessageType.SC_ON_CONNECT_SYNC)

            elif msg_type == TMI2MessageType.C_RACE_FINISHED:
                # Track finished before episode_length: restart seamlessly within the 1000-step chunk
                num_finishes += 1
                awaiting_reset = True
                self._set_inputs(neutral_action)
                self._send_cmd(TMI2MessageType.C_GIVE_UP)
                policy.reset(self.rng)

        self.last_episode_finishes = num_finishes
        return frames, actions, states


def run_collection(
    cfg: CollectorConfig,
    worker_id: int = 0,
    start_episode: int = 0,
    seed: int = 42,
    auto_load_map: bool = False,
    connect_timeout_s: int = 15,
    num_workers: int = 1,
    replays_first: bool = False,
) -> List[Path]:
    scheduler = build_policy_scheduler(cfg)
    physics_sampler = PhysicsSampler(cfg.physics_variation)
    replay_files = sorted(cfg.replay_inputs_dir.glob("*.txt")) if cfg.replay_inputs_dir.is_dir() else []
    if worker_id == 0:
        if replay_files:
            print(f"[collector] Loaded {len(replay_files)} replay scripts from '{cfg.replay_inputs_dir}'.", flush=True)
        else:
            print(
                f"[collector] WARNING: No .txt replay scripts found in '{cfg.replay_inputs_dir}'! "
                "clean_replay/noisy_replay will fall back to random sticky_explorer driving. "
                "Run: python -m src.fetch_replays --count 0 --out-dir tools/replays_txt",
                flush=True,
            )
    rng = np.random.default_rng(seed + worker_id * 10_000)
    # Shuffle replay list with a shared seed, then shard disjointly across workers
    # so workers never overlap and consecutive runs/episodes never repeat the same replay.
    if replay_files:
        shared_rng = np.random.default_rng(seed)
        perm = shared_rng.permutation(len(replay_files))
        shuffled_replays = [replay_files[int(idx)] for idx in perm]
        worker_replays = shuffled_replays[worker_id :: max(1, num_workers)] or shuffled_replays
    else:
        worker_replays = []
    worker_clean_policy: Optional[CleanReplayPolicy] = (
        CleanReplayPolicy(
            replay_paths=worker_replays,
            step_period_ms=cfg.step_period_ms,
            sequential=True,
        )
        if worker_replays
        else None
    )
    worker_dir = cfg.output_dir / f"worker_{worker_id:02d}"
    worker_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    if cfg.tmi_backend == "mock":
        collector: Any = MockTMNFCollector(cfg, seed=seed + worker_id)
    elif cfg.tmi_backend == "tmi2":
        collector = TMI2SocketCollector(cfg, seed=seed + worker_id)
        collector.connect(wait_timeout_s=connect_timeout_s, auto_load_map=auto_load_map)
    else:
        raise ValueError(f"Unsupported tmi_backend '{cfg.tmi_backend}'. Use 'tmi2' or 'mock'.")

    t0 = time.time()
    try:
        for i in range(cfg.num_episodes):
            ep_idx = start_episode + i
            out_path = worker_dir / f"ep_{ep_idx:06d}.hdf5"
            if out_path.exists():
                saved.append(out_path)
                continue

            replay_source = ""
            if (
                replays_first
                and worker_clean_policy is not None
                and worker_clean_policy._cursor < len(worker_replays)
            ):
                policy: BasePolicy = worker_clean_policy
                policy.reset(rng)
                replay_source = worker_clean_policy.current_replay_name
                # Exact replays run under nominal native physics so the recorded inputs finish cleanly
                physics_init = PhysicsProfile(1.0, 1.0)
                physics_switch = None
            else:
                policy = scheduler.sample_policy(rng)
                if isinstance(policy, CleanReplayPolicy):
                    replay_source = policy.current_replay_name
                physics_init, physics_switch = physics_sampler.sample_episode_schedule(cfg.episode_length, rng)

            # Auto-reconnect & retry on transient socket stalls/timeouts
            max_attempts = 5 if cfg.tmi_backend == "tmi2" else 1
            for attempt in range(max_attempts):
                try:
                    frames, actions, states = collector.collect_episode(
                        policy,
                        physics_init=physics_init,
                        physics_switch=physics_switch,
                    )
                    break
                except (OSError, ConnectionError, TimeoutError) as exc:
                    if attempt + 1 >= max_attempts:
                        raise
                    print(
                        f"[worker {worker_id}] ep {ep_idx} stalled/disconnected ({exc}); "
                        f"reconnecting (attempt {attempt + 2}/{max_attempts})...",
                        flush=True,
                    )
                    collector.close()
                    time.sleep(2.0)
                    collector.connect(wait_timeout_s=connect_timeout_s, auto_load_map=auto_load_map)
                    policy.reset(rng)

            num_finishes = int(getattr(collector, "last_episode_finishes", 0))
            write_episode_hdf5(
                out_path=out_path,
                frames_bgr=frames,
                actions=actions,
                states=states if cfg.record_telemetry else None,
                metadata={
                    "track_name": cfg.track_name,
                    "policy_name": policy.name,
                    "replay_source": replay_source,
                    "num_finishes": num_finishes,
                    "step_period_ms": cfg.step_period_ms,
                    "episode_length": cfg.episode_length,
                    "frame_height": cfg.frame_height,
                    "frame_width": cfg.frame_width,
                    "worker_id": worker_id,
                    "gravity_scale_init": physics_init.gravity_scale,
                    "speed_scale_init": physics_init.speed_scale,
                    "mid_episode_physics_switch": physics_switch is not None,
                },
            )
            saved.append(out_path)
            elapsed = time.time() - t0
            src_tag = f", replay={replay_source}" if replay_source else ""
            print(
                f"[worker {worker_id}] saved {out_path.name} "
                f"({len(frames)} steps, policy={policy.name}{src_tag}, finishes={num_finishes}, "
                f"g={physics_init.gravity_scale:.2f}, v={physics_init.speed_scale:.2f}, "
                f"{i + 1}/{cfg.num_episodes}, {elapsed:.1f}s)",
                flush=True,
            )
    finally:
        if hasattr(collector, "close"):
            collector.close()

    return saved


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect Trackmania RGB+action HDF5 episodes for DIAMOND.")
    p.add_argument("--config", type=Path, default=None, help="Path to YAML collector config")
    p.add_argument("--backend", choices=["tmi2", "mock"], default=None, help="Override tmi_backend")
    p.add_argument("--track", type=str, default=None, help="Override track_name (e.g. A01-Race)")
    p.add_argument("--output-dir", type=Path, default=None, help="Override output_dir")
    p.add_argument("--num-episodes", type=int, default=None, help="Override num_episodes")
    p.add_argument("--episode-length", type=int, default=None, help="Override episode_length")
    p.add_argument("--worker-id", type=int, default=0, help="Worker index for parallel instances")
    p.add_argument("--num-workers", type=int, default=1, help="Total parallel workers (used to shard exact replays)")
    p.add_argument("--start-episode", type=int, default=0, help="Starting episode index")
    p.add_argument("--tmi-port", type=int, default=None, help="Override TMInterface2 socket port")
    p.add_argument(
        "--replays-first",
        action="store_true",
        help="Deterministically collect every exact .txt replay under native physics before mixed exploration",
    )
    p.add_argument(
        "--auto-load-map",
        action="store_true",
        help="Send `map <track>.Challenge.Gbx` on connect and wait until simulation starts stepping",
    )
    p.add_argument(
        "--connect-timeout",
        type=int,
        default=15,
        help="Seconds to retry connecting to TMInterface socket while TMNF boots",
    )
    p.add_argument("--no-telemetry", action="store_true", help="Disable per-step frame_{i}_state telemetry logging")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.backend is not None:
        cfg.tmi_backend = args.backend
    if args.track is not None:
        cfg.track_name = args.track
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.num_episodes is not None:
        cfg.num_episodes = args.num_episodes
    if args.episode_length is not None:
        cfg.episode_length = args.episode_length
    if args.tmi_port is not None:
        cfg.tmi_port = args.tmi_port
    if args.no_telemetry:
        cfg.record_telemetry = False

    run_collection(
        cfg,
        worker_id=args.worker_id,
        start_episode=args.start_episode,
        seed=args.seed,
        auto_load_map=args.auto_load_map,
        connect_timeout_s=args.connect_timeout,
        num_workers=args.num_workers,
        replays_first=args.replays_first,
    )


if __name__ == "__main__":
    main()
