"""Fetch and extract TMInterface .txt input scripts from .Replay.gbx files and TMNF-Exchange.

Usage:
    # Download 20 real A01-Race replays from tmnf.exchange + extract local A01-Race .Replay.gbx files
    python -m src.fetch_replays --tmx-track-id 2233 --count 20 --out-dir data/replays_txt
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import types
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _ensure_lzo_shim() -> None:
    """Provide an `lzo` module backed by `lzallright` when `python-lzo` isn't installed."""
    if "lzo" in sys.modules:
        return
    try:
        import lzo  # noqa: F401
    except ImportError:
        import lzallright

        lzo_mod = types.ModuleType("lzo")
        lzo_mod.decompress = (  # type: ignore[attr-defined]
            lambda data, header, size: lzallright.LZOCompressor.decompress(data, output_size_hint=size)
        )
        sys.modules["lzo"] = lzo_mod


def extract_replay_gbx_to_tmi_txt(
    gbx_path: Path,
    keyboard_only: bool = True,
) -> Tuple[int, List[str]]:
    """Extract (race_time_ms, tmi_script_lines) from a TMNF .Replay.gbx file.

    When `keyboard_only=True` (default), replays containing analog `Steer` or `Gas`
    events are skipped because thresholding partial analog steering (e.g. 18%) to
    100% digital left/right causes immediate wall crashes.

    In TMNF CTN_GHOST control_entries, timestamps are recorded 10 ms ahead of
    TMInterface's `simManager.RaceTime` (e.g. Accelerate at t=10 -> RaceTime=0),
    so we subtract 10 ms to align with `OnRunStep(RaceTime)`.
    """
    _ensure_lzo_shim()
    from pygbx import Gbx, GbxType

    gbx = Gbx(str(gbx_path))
    ghost = gbx.get_class_by_id(GbxType.CTN_GHOST)
    if ghost is None or not getattr(ghost, "control_entries", None):
        return 0, []

    if keyboard_only:
        event_names = {str(e.event_name) for e in ghost.control_entries}
        if "Steer" in event_names or "Gas" in event_names:
            return 0, []

    race_time_ms = int(getattr(ghost, "race_time", 0) or 0)
    lines: List[str] = [f"# Source: {gbx_path.name} (race_time_ms={race_time_ms})"]
    state: Dict[str, bool] = {"up": False, "down": False, "left": False, "right": False}

    def _emit(t_ms: int, key: str, pressed: bool) -> None:
        if state[key] == pressed:
            return
        state[key] = pressed
        cmd = "press" if pressed else "rel"
        lines.append(f"{max(0, t_ms)} {cmd} {key}")

    for entry in ghost.control_entries:
        raw_t = int(entry.time)
        if raw_t < 0:
            continue
        t_ms = max(0, raw_t - 10)
        name = str(entry.event_name)
        enabled = bool(entry.enabled)

        if name == "Accelerate":
            _emit(t_ms, "up", enabled)
        elif name == "Brake":
            _emit(t_ms, "down", enabled)
        elif name == "SteerLeft":
            _emit(t_ms, "left", enabled)
        elif name == "SteerRight":
            _emit(t_ms, "right", enabled)
        elif name == "Steer":
            # TMNF CGameCtnGhost analog steering:
            # flags == 255 -> negative (right): val = enabled - 65536
            # flags == 0   -> positive (left):  val = enabled
            flags = int(getattr(entry, "flags", 0) or 0)
            en = int(entry.enabled)
            val = (en - 65536) if flags == 255 else en
            _emit(t_ms, "left", val > 12000)
            _emit(t_ms, "right", val < -12000)
        elif name == "Gas":
            flags = int(getattr(entry, "flags", 0) or 0)
            en = int(entry.enabled)
            val = (en - 65536) if flags == 255 else en
            _emit(t_ms, "up", val > 1000)

    # Release any still-held keys at finish
    end_ms = max(race_time_ms, 1000)
    for key in ("up", "down", "left", "right"):
        if state[key]:
            _emit(end_ms, key, False)

    return race_time_ms, lines


def fetch_tmx_replays(
    track_id: int,
    count: int,
    out_dir: Path,
    cache_dir: Path,
    keyboard_only: bool = True,
    max_scan: Optional[int] = None,
) -> int:
    """Download distinct-player replays from TMNF-Exchange until `count` valid scripts are extracted.

    Paginates through TMX in batches of 100, skipping analog replays when `keyboard_only=True`,
    and stops once `count` scripts are written (or `max_scan` candidates have been inspected).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_lzo_shim()

    scan_limit = max_scan if max_scan is not None else max(count * 8, 2000)

    def _process_one(item: Dict[str, Any]) -> bool:
        rid = int(item["ReplayId"])
        rtime = int(item.get("ReplayTime", 0))
        user = str((item.get("User") or {}).get("Name", "player"))
        safe_user = "".join(c if c.isalnum() else "_" for c in user)[:20] or "player"
        gbx_path = cache_dir / f"tmx_{track_id}_{rid}.Replay.gbx"
        txt_path = out_dir / f"tmx_{track_id}_{rid}_{rtime}ms_{safe_user}.txt"

        if txt_path.exists() or any(out_dir.glob(f"*tmx_{track_id}_{rid}_*.txt")):
            return True

        try:
            if not gbx_path.exists():
                dl_req = urllib.request.Request(
                    f"https://tmnf.exchange/recordgbx/{rid}",
                    headers={"User-Agent": "trackmania-world-model/1.0"},
                )
                with urllib.request.urlopen(dl_req, timeout=20) as dl:
                    gbx_path.write_bytes(dl.read())

            _, lines = extract_replay_gbx_to_tmi_txt(gbx_path, keyboard_only=keyboard_only)
            if len(lines) >= 4:
                txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return True
        except Exception as exc:
            print(f"[fetch_replays] Skipping replay {rid}: {exc}", flush=True)
        return False

    written = 0
    scanned = 0
    after_id: Optional[int] = None

    with ThreadPoolExecutor(max_workers=8) as pool:
        while written < count and scanned < scan_limit:
            page_size = min(100, scan_limit - scanned)
            url = (
                f"https://tmnf.exchange/api/replays?trackId={track_id}&count={page_size}&best=1"
                f"&fields=ReplayId,ReplayTime,User.Name"
            )
            if after_id is not None:
                url += f"&after={after_id}"
            req = urllib.request.Request(url, headers={"User-Agent": "trackmania-world-model/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            page = payload.get("Results", payload) if isinstance(payload, dict) else payload
            if not page:
                break

            scanned += len(page)
            after_id = int(page[-1]["ReplayId"])

            futs = [pool.submit(_process_one, item) for item in page]
            for fut in as_completed(futs):
                if fut.result():
                    written += 1

            print(
                f"[fetch_replays] Scanned {scanned} TMX replays -> {written}/{count} keyboard-only scripts ready...",
                flush=True,
            )

            if isinstance(payload, dict) and not payload.get("More", False):
                break

    return written


def extract_local_replays(paths: List[Path], out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for p in paths:
        if not p.is_file():
            continue
        try:
            rtime, lines = extract_replay_gbx_to_tmi_txt(p)
            if len(lines) >= 4:
                stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in p.stem)
                out_path = out_dir / f"local_{stem}_{rtime}ms.txt"
                if not out_path.exists():
                    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                written += 1
        except Exception as exc:
            print(f"[fetch_replays] Skipping local {p.name}: {exc}", flush=True)
    return written


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Fetch & extract TMInterface .txt replays for world-model collection.")
    p.add_argument("--tmx-track-id", type=int, default=2233, help="TMNF-Exchange track ID (2233 = A01-Race)")
    p.add_argument("--count", type=int, default=20, help="Number of TMX replays to download (0 = offline cache only)")
    p.add_argument("--out-dir", type=Path, default=Path("tools/replays_txt"), help="Output .txt directory")
    p.add_argument("--cache-dir", type=Path, default=Path("tools/replays_gbx"), help="Cache dir for .Replay.gbx")
    p.add_argument("--local-gbx", type=Path, nargs="*", default=[], help="Extra local .Replay.gbx files to extract")
    args = p.parse_args(argv)

    local_paths = list(args.local_gbx)
    if args.count == 0 and not local_paths and args.cache_dir.is_dir():
        local_paths = sorted(args.cache_dir.glob("*.gbx"))

    n_local = extract_local_replays(local_paths, args.out_dir)
    n_tmx = fetch_tmx_replays(args.tmx_track_id, args.count, args.out_dir, args.cache_dir) if args.count > 0 else 0
    total = len(list(args.out_dir.glob("*.txt"))) if args.out_dir.is_dir() else 0
    print(f"[fetch_replays] Ready: {n_local} local + {n_tmx} TMX extracted -> {total} total scripts in {args.out_dir}")


if __name__ == "__main__":
    main()
