"""TMNF + TMInterface RGB+action data collector for DIAMOND world models.

Writes DIAMOND-compatible HDF5 episodes directly:
  - frame_{i}_x : uint8 (H, W, 3) in BGR order (matches DIAMOND CSGOHdf5Dataset)
  - frame_{i}_y : float32 (4,) multi-hot [gas, brake, left, right]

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

from .actions import ACTION_NAMES, TrackmaniaAction
from .policies import (
    BasePolicy,
    CrashAndReversePolicy,
    MixedPolicyScheduler,
    NoisyReplayPolicy,
    StickyExplorerPolicy,
)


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
    compression: Optional[str] = None,
) -> Path:
    """Atomically write an episode in DIAMOND CSGOHdf5Dataset format."""
    if len(frames_bgr) != len(actions):
        raise ValueError(f"Frame/action length mismatch: {len(frames_bgr)} vs {len(actions)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".hdf5.tmp")

    with h5py.File(tmp_path, "w") as f:
        for k, v in metadata.items():
            f.attrs[k] = v if isinstance(v, (int, float, str, bool)) else json.dumps(v)
        f.attrs["color_order"] = "BGR"
        f.attrs["action_names"] = ",".join(ACTION_NAMES)
        f.attrs["num_steps"] = len(frames_bgr)

        for i, (frame, act) in enumerate(zip(frames_bgr, actions)):
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Expected uint8 (H, W, 3) BGR frame, got {frame.dtype} {frame.shape}")
            f.create_dataset(f"frame_{i}_x", data=frame, dtype=np.uint8, compression=compression)
            f.create_dataset(f"frame_{i}_y", data=np.asarray(act, dtype=np.float32), dtype=np.float32)

    tmp_path.replace(out_path)
    return out_path


@dataclass
class CollectorConfig:
    track_name: str = "A01-Race"
    output_dir: Path = Path("data/raw_hdf5")
    frame_height: int = 150
    frame_width: int = 280
    step_period_ms: int = 60
    episode_length: int = 1000
    num_episodes: int = 100
    tmi_backend: str = "tmi2"
    tmi_port: int = 8477
    tmi_server_name: str = "TMInterface0"
    game_speed: float = 2.0
    window_title: str = "TrackMania"
    replay_inputs_dir: Path = Path("data/replays_txt")
    replay_perturb_prob: float = 0.35
    replay_noise_scale: float = 0.08
    policy_mix: Dict[str, float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.replay_inputs_dir = Path(self.replay_inputs_dir)
        if self.policy_mix is None:
            self.policy_mix = {
                "sticky_explorer": 0.35,
                "noisy_replay": 0.45,
                "crash_and_reverse": 0.20,
            }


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
        "noisy_replay": NoisyReplayPolicy(
            replay_paths=replay_files,
            perturb_prob=cfg.replay_perturb_prob,
            step_noise_prob=cfg.replay_noise_scale,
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

    def collect_episode(self, policy: BasePolicy) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        h, w = self.cfg.frame_height, self.cfg.frame_width
        frames: List[np.ndarray] = []
        actions: List[np.ndarray] = []
        car_x = 0.0
        speed = 0.0
        dist = 0.0

        for step in range(self.cfg.episode_length):
            time_ms = step * self.cfg.step_period_ms
            act = policy.act(step, time_ms, self.rng)

            # Simple toy kinematics so frames visibly respond to actions
            accel = (1.5 if act.gas else 0.0) - (2.0 if act.brake else 0.0) - 0.05 * speed
            speed = float(np.clip(speed + accel * 0.1, -3.0, 12.0))
            steer = (-1.0 if act.left else 0.0) + (1.0 if act.right else 0.0)
            car_x = float(np.clip(car_x + steer * 0.04 * (0.3 + abs(speed) * 0.1), -1.0, 1.0))
            dist += speed * 0.25

            frame = np.zeros((h, w, 3), dtype=np.uint8)
            horizon = h // 3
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

            frames.append(frame)
            actions.append(act.to_vector())

        return frames, actions


class TMI2SocketCollector:
    """Collects synchronized RGB frames + inputs via TMInterface 2.1.4 (Linesight Python_Link.as).

    Works on both Windows and Linux (Wine/Proton) and captures frames directly
    from TMNF's backbuffer (immune to window occlusion).
    """

    def __init__(self, cfg: CollectorConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.sock: Optional[socket.socket] = None

    def connect(self, host: str = "127.0.0.1", timeout_s: int = 15) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        sock.connect((host, self.cfg.tmi_port))
        self.sock = sock
        self._send_i32(TMI2MessageType.C_SET_ON_STEP_PERIOD, self.cfg.step_period_ms)
        self._send_f32(TMI2MessageType.C_SET_SPEED, self.cfg.game_speed)
        self._send_cmd(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)
        # Request RGBA frames at target resolution directly from TMInterface
        self.sock.sendall(
            struct.pack("iii", TMI2MessageType.C_REQUEST_FRAME, self.cfg.frame_width, self.cfg.frame_height)
        )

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

    def _send_f32(self, msg: TMI2MessageType, val: float) -> None:
        assert self.sock is not None
        self.sock.sendall(struct.pack("if", int(msg), float(val)))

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

    def collect_episode(self, policy: BasePolicy) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        assert self.sock is not None
        self._send_cmd(TMI2MessageType.C_GIVE_UP)
        frames: List[np.ndarray] = []
        actions: List[np.ndarray] = []
        w, h = self.cfg.frame_width, self.cfg.frame_height
        expected_bytes = w * h * 4
        pending_action = TrackmaniaAction()
        step_idx = 0

        while len(frames) < self.cfg.episode_length:
            msg_type = struct.unpack("i", _recv_exact(self.sock, 4))[0]

            if msg_type == TMI2MessageType.SC_RUN_STEP_SYNC:
                time_ms = struct.unpack("i", _recv_exact(self.sock, 4))[0]
                if time_ms >= 0:
                    pending_action = policy.act(step_idx, time_ms, self.rng)
                    self._set_inputs(pending_action)
                    step_idx += 1
                self._send_cmd(TMI2MessageType.SC_RUN_STEP_SYNC)

            elif msg_type == TMI2MessageType.SC_REQUESTED_FRAME_SYNC:
                raw = _recv_exact(self.sock, expected_bytes)
                rgba = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
                bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
                if step_idx > 0:
                    frames.append(bgr)
                    actions.append(pending_action.to_vector())
                self._send_cmd(TMI2MessageType.SC_REQUESTED_FRAME_SYNC)

            elif msg_type == TMI2MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC:
                _recv_exact(self.sock, 8)
                self._send_cmd(TMI2MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC)

            elif msg_type == TMI2MessageType.SC_LAP_COUNT_CHANGED_SYNC:
                _recv_exact(self.sock, 4)
                self._send_cmd(TMI2MessageType.SC_LAP_COUNT_CHANGED_SYNC)

            elif msg_type == TMI2MessageType.SC_ON_CONNECT_SYNC:
                self._send_cmd(TMI2MessageType.SC_ON_CONNECT_SYNC)

            elif msg_type == TMI2MessageType.C_RACE_FINISHED:
                # Track finished before episode_length: restart seamlessly within the 1000-step chunk
                self._send_cmd(TMI2MessageType.C_GIVE_UP)
                policy.reset(self.rng)

        return frames, actions


def run_collection(
    cfg: CollectorConfig,
    worker_id: int = 0,
    start_episode: int = 0,
    seed: int = 42,
) -> List[Path]:
    scheduler = build_policy_scheduler(cfg)
    rng = np.random.default_rng(seed + worker_id * 10_000)
    worker_dir = cfg.output_dir / f"worker_{worker_id:02d}"
    worker_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    if cfg.tmi_backend == "mock":
        collector: Any = MockTMNFCollector(cfg, seed=seed + worker_id)
    elif cfg.tmi_backend == "tmi2":
        collector = TMI2SocketCollector(cfg, seed=seed + worker_id)
        collector.connect()
    else:
        raise ValueError(f"Unsupported tmi_backend '{cfg.tmi_backend}'. Use 'tmi2' or 'mock'.")

    t0 = time.time()
    try:
        for i in range(cfg.num_episodes):
            ep_idx = start_episode + i
            policy = scheduler.sample_policy(rng)
            frames, actions = collector.collect_episode(policy)
            out_path = worker_dir / f"ep_{ep_idx:06d}.hdf5"
            write_episode_hdf5(
                out_path=out_path,
                frames_bgr=frames,
                actions=actions,
                metadata={
                    "track_name": cfg.track_name,
                    "policy_name": policy.name,
                    "step_period_ms": cfg.step_period_ms,
                    "episode_length": cfg.episode_length,
                    "frame_height": cfg.frame_height,
                    "frame_width": cfg.frame_width,
                    "worker_id": worker_id,
                },
            )
            saved.append(out_path)
            elapsed = time.time() - t0
            print(
                f"[worker {worker_id}] saved {out_path.name} "
                f"({len(frames)} steps, policy={policy.name}, {i + 1}/{cfg.num_episodes}, {elapsed:.1f}s)"
            )
    finally:
        if hasattr(collector, "close"):
            collector.close()

    return saved


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect Trackmania RGB+action HDF5 episodes for DIAMOND.")
    p.add_argument("--config", type=Path, default=None, help="Path to YAML collector config")
    p.add_argument("--backend", choices=["tmi2", "mock"], default=None, help="Override tmi_backend")
    p.add_argument("--output-dir", type=Path, default=None, help="Override output_dir")
    p.add_argument("--num-episodes", type=int, default=None, help="Override num_episodes")
    p.add_argument("--episode-length", type=int, default=None, help="Override episode_length")
    p.add_argument("--worker-id", type=int, default=0, help="Worker index for parallel instances")
    p.add_argument("--start-episode", type=int, default=0, help="Starting episode index")
    p.add_argument("--tmi-port", type=int, default=None, help="Override TMInterface2 socket port")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.backend is not None:
        cfg.tmi_backend = args.backend
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.num_episodes is not None:
        cfg.num_episodes = args.num_episodes
    if args.episode_length is not None:
        cfg.episode_length = args.episode_length
    if args.tmi_port is not None:
        cfg.tmi_port = args.tmi_port

    run_collection(cfg, worker_id=args.worker_id, start_episode=args.start_episode, seed=args.seed)


if __name__ == "__main__":
    main()
