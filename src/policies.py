"""Diverse driving policies for collecting world-model training data.

A playable world model needs far broader state coverage than leaderboard replays:
it must observe high-speed racing lines, drifts, wall impacts, grass/off-track
driving, braking, reversing, and recovery maneuvers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import re

import numpy as np

from .actions import TrackmaniaAction


class BasePolicy:
    name: str = "base"
    needs_10ms_ticks: bool = False

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def act(self, step_idx: int, time_ms: int, rng: np.random.Generator) -> TrackmaniaAction:
        raise NotImplementedError


class StickyExplorerPolicy(BasePolicy):
    """Correlated (sticky) random driving policy with realistic hold durations.

    Pure per-frame i.i.d. random actions cause the car to wiggle in place.
    Holding gas/steering/braking for 0.2s-2.0s produces realistic curves,
    drifts, wall hits, and off-track trajectories.
    """

    name = "sticky_explorer"

    def __init__(
        self,
        gas_prob: float = 0.80,
        brake_prob: float = 0.14,
        steer_prob: float = 0.65,
        min_hold: int = 3,
        max_hold: int = 24,
    ) -> None:
        self.gas_prob = gas_prob
        self.brake_prob = brake_prob
        self.steer_prob = steer_prob
        self.min_hold = min_hold
        self.max_hold = max_hold
        self._current = TrackmaniaAction(gas=True)
        self._remaining = 0

    def reset(self, rng: np.random.Generator) -> None:
        self._remaining = 0
        self._current = TrackmaniaAction(gas=True)

    def act(self, step_idx: int, time_ms: int, rng: np.random.Generator) -> TrackmaniaAction:
        if self._remaining <= 0:
            gas = bool(rng.random() < self.gas_prob)
            brake = bool(rng.random() < self.brake_prob)
            steer_roll = rng.random()
            if steer_roll < self.steer_prob / 2.0:
                left, right = True, False
            elif steer_roll < self.steer_prob:
                left, right = False, True
            else:
                left, right = False, False
            self._current = TrackmaniaAction(gas=gas, brake=brake, left=left, right=right)
            self._remaining = int(rng.integers(self.min_hold, self.max_hold + 1))
        self._remaining -= 1
        return self._current


class CrashAndReversePolicy(BasePolicy):
    """Deliberately exercises braking, reversing, 3-point turns, and wall bumps."""

    name = "crash_and_reverse"

    def __init__(self) -> None:
        self._phase_steps = 0
        self._action = TrackmaniaAction(gas=True)

    def reset(self, rng: np.random.Generator) -> None:
        self._phase_steps = 0

    def act(self, step_idx: int, time_ms: int, rng: np.random.Generator) -> TrackmaniaAction:
        if self._phase_steps <= 0:
            mode = rng.choice(["accelerate_turn", "hard_brake_reverse", "drift", "coast"], p=[0.40, 0.30, 0.20, 0.10])
            steer_dir = int(rng.choice([-1, 0, 1], p=[0.4, 0.2, 0.4]))
            left, right = steer_dir == -1, steer_dir == 1
            if mode == "accelerate_turn":
                self._action = TrackmaniaAction(gas=True, brake=False, left=left, right=right)
                self._phase_steps = int(rng.integers(10, 45))
            elif mode == "hard_brake_reverse":
                self._action = TrackmaniaAction(gas=False, brake=True, left=left, right=right)
                self._phase_steps = int(rng.integers(12, 40))
            elif mode == "drift":
                self._action = TrackmaniaAction(gas=True, brake=True, left=left, right=right)
                self._phase_steps = int(rng.integers(6, 20))
            else:
                self._action = TrackmaniaAction(gas=False, brake=False, left=left, right=right)
                self._phase_steps = int(rng.integers(5, 18))
        self._phase_steps -= 1
        return self._action


@dataclass
class ReplayEvent:
    start_ms: int
    end_ms: int
    key: str  # "up", "down", "left", "right"


def parse_tmi_input_script(path: Path) -> List[ReplayEvent]:
    """Parse a TMInterface .txt input script into timed key events.

    Supports standard TMInterface syntax:
      - `<start>-<end> press <up|down|left|right>`
      - `<time> press <key>` / `<time> rel <key>`
    """
    events: List[ReplayEvent] = []
    open_presses: Dict[str, int] = {}
    range_re = re.compile(r"^\s*(\d+)-(\d+)\s+press\s+(up|down|left|right)\s*$", re.IGNORECASE)
    single_re = re.compile(r"^\s*(\d+)\s+(press|rel)\s+(up|down|left|right)\s*$", re.IGNORECASE)

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = range_re.match(line)
        if m:
            events.append(ReplayEvent(int(m.group(1)), int(m.group(2)), m.group(3).lower()))
            continue
        m = single_re.match(line)
        if m:
            t, cmd, key = int(m.group(1)), m.group(2).lower(), m.group(3).lower()
            if cmd == "press":
                open_presses[key] = t
            elif cmd == "rel" and key in open_presses:
                events.append(ReplayEvent(open_presses.pop(key), t, key))

    for key, start_t in open_presses.items():
        events.append(ReplayEvent(start_t, start_t + 60_000, key))
    return events


class NoisyReplayPolicy(BasePolicy):
    """Plays back a TMInterface .txt replay and optionally branches off into exploration.

    This is the most effective way to get high-speed coverage of the entire track
    *plus* realistic off-line mistakes and crash recoveries at every corner.
    """

    name = "noisy_replay"

    def __init__(
        self,
        replay_paths: List[Path],
        perturb_prob: float = 0.35,
        step_noise_prob: float = 0.08,
        step_period_ms: int = 60,
    ) -> None:
        self.replays = [parse_tmi_input_script(p) for p in replay_paths if p.is_file()]
        self.perturb_prob = perturb_prob
        self.step_noise_prob = step_noise_prob
        self.step_period_ms = max(1, int(step_period_ms))
        self.needs_10ms_ticks = bool(self.replays)
        self._fallback = StickyExplorerPolicy()
        self._active_events: List[ReplayEvent] = []
        self._branch_off_ms: Optional[int] = None
        self._max_replay_ms: int = 0
        self._last_fallback_action: TrackmaniaAction = TrackmaniaAction(gas=True)
        self._last_noise_action: Optional[TrackmaniaAction] = None

    def reset(self, rng: np.random.Generator) -> None:
        self._fallback.reset(rng)
        self._last_fallback_action = TrackmaniaAction(gas=True)
        self._last_noise_action = None
        if not self.replays:
            self._active_events = []
            self._branch_off_ms = 0
            return
        idx = int(rng.integers(0, len(self.replays)))
        self._active_events = self.replays[idx]
        self._max_replay_ms = max((e.end_ms for e in self._active_events), default=0)
        if self._max_replay_ms > 2000 and rng.random() < self.perturb_prob:
            # Follow the expert replay up to a random point, then explore off-line
            self._branch_off_ms = int(rng.integers(1000, self._max_replay_ms))
        else:
            self._branch_off_ms = None

    def act(self, step_idx: int, time_ms: int, rng: np.random.Generator) -> TrackmaniaAction:
        in_fallback = (
            not self._active_events
            or (self._branch_off_ms is not None and time_ms >= self._branch_off_ms)
            or time_ms > self._max_replay_ms
        )
        if in_fallback:
            # When ticking at 10ms, only advance StickyExplorer on capture boundaries
            # so hold durations remain identical to 60ms stepping.
            if time_ms % self.step_period_ms == 0 or not self.needs_10ms_ticks:
                self._last_fallback_action = self._fallback.act(step_idx, time_ms, rng)
            return self._last_fallback_action

        active = {"up": False, "down": False, "left": False, "right": False}
        for ev in self._active_events:
            if ev.start_ms <= time_ms < ev.end_ms:
                active[ev.key] = True

        # Small action jitter (evaluated only on capture boundaries so 10ms ticking doesn't 6x noise)
        if self.step_noise_prob > 0.0:
            if time_ms % self.step_period_ms == 0:
                if rng.random() < self.step_noise_prob:
                    flip_key = str(rng.choice(["left", "right", "down"]))
                    active[flip_key] = not active[flip_key]
                    self._last_noise_action = TrackmaniaAction(
                        gas=active["up"],
                        brake=active["down"],
                        left=active["left"],
                        right=active["right"],
                    )
                else:
                    self._last_noise_action = None
            if self._last_noise_action is not None:
                return self._last_noise_action

        return TrackmaniaAction(
            gas=active["up"],
            brake=active["down"],
            left=active["left"],
            right=active["right"],
        )


class CleanReplayPolicy(NoisyReplayPolicy):
    """Plays back real TMInterface .txt replays cleanly with zero noise or branch-off.

    When given multiple replays with `sequential=True` (default), advances to the
    next distinct replay on every `reset()` so consecutive runs inside a 1000-step
    episode (and across episodes) never repeat the same replay back-to-back.
    """

    name = "clean_replay"

    def __init__(
        self,
        replay_paths: List[Path],
        fixed_index: Optional[int] = None,
        step_period_ms: int = 60,
        sequential: bool = True,
    ) -> None:
        valid_paths = [p for p in replay_paths if p.is_file()]
        super().__init__(
            replay_paths=valid_paths,
            perturb_prob=0.0,
            step_noise_prob=0.0,
            step_period_ms=step_period_ms,
        )
        self.replay_names: List[str] = [p.name for p in valid_paths]
        self.fixed_index = fixed_index
        self.sequential = sequential
        self._cursor: int = 0
        self.current_replay_name: str = ""

    def reset(self, rng: np.random.Generator) -> None:
        self._fallback.reset(rng)
        self._last_fallback_action = TrackmaniaAction(gas=True)
        self._last_noise_action = None
        if not self.replays:
            self._active_events = []
            self._branch_off_ms = 0
            self._max_replay_ms = 0
            self.current_replay_name = ""
            return
        if self.fixed_index is not None:
            idx = self.fixed_index % len(self.replays)
        elif self.sequential:
            idx = self._cursor % len(self.replays)
            self._cursor += 1
        else:
            idx = int(rng.integers(0, len(self.replays)))
        self._active_events = self.replays[idx]
        self._max_replay_ms = max((e.end_ms for e in self._active_events), default=0)
        self.current_replay_name = self.replay_names[idx] if idx < len(self.replay_names) else ""
        self._branch_off_ms = None


class ExternalAgentPolicy(BasePolicy):
    """Wraps an external policy (e.g., a Linesight RL checkpoint) with epsilon noise."""

    name = "external_agent"

    def __init__(
        self,
        agent_fn: Callable[[int, int], TrackmaniaAction],
        epsilon: float = 0.15,
    ) -> None:
        self.agent_fn = agent_fn
        self.epsilon = epsilon
        self._explorer = StickyExplorerPolicy()

    def reset(self, rng: np.random.Generator) -> None:
        self._explorer.reset(rng)

    def act(self, step_idx: int, time_ms: int, rng: np.random.Generator) -> TrackmaniaAction:
        if rng.random() < self.epsilon:
            return self._explorer.act(step_idx, time_ms, rng)
        return self.agent_fn(step_idx, time_ms)


class MixedPolicyScheduler:
    """Samples one driving policy per episode according to configured weights."""

    def __init__(self, policies: List[Tuple[BasePolicy, float]]) -> None:
        if not policies:
            raise ValueError("Must provide at least one policy")
        self.policies = [p for p, _ in policies]
        weights = np.array([w for _, w in policies], dtype=np.float64)
        self.probs = weights / weights.sum()

    def sample_policy(self, rng: np.random.Generator) -> BasePolicy:
        idx = int(rng.choice(len(self.policies), p=self.probs))
        policy = self.policies[idx]
        policy.reset(rng)
        return policy
