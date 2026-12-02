"""100% Modal-hosted Trackmania Nations Forever (TMNF) data collector (Wine + Xvfb + noVNC).

Lets you set up TMNF + TMInterface ONCE inside a browser VNC tab hosted on Modal
(zero local Windows Trackmania install needed), persist the Wine prefix on your
Modal Volume, and then run N parallel headless cloud workers that write episodes
directly into `/vol/data/raw_hdf5` for `modal_app/train_diamond.py`.

Usage:
    # Step 1 (one-time, ~5-10 min): Open browser VNC to finish TMNF profile & TMLoader setup
    modal run modal_app/collect_on_modal.py --mode setup

    # Step 2: Collect 1,800 episodes (~30h gameplay) across 10 parallel Modal containers (~45-75 min)
    modal run --detach modal_app/collect_on_modal.py --mode collect --workers 10 --total-episodes 1800

    # Step 3: Build DIAMOND dataset & launch 4x H100 training (all on the same Modal Volume)
    modal run modal_app/train_diamond.py --mode build-dataset --raw-dir raw_hdf5 --dataset-name diamond_trackmania
    modal run --detach modal_app/train_diamond.py --run-name a01_proto --preset proto --epochs 300

    # Optional: 2-minute synthetic smoke test on Modal without setting up TMNF first
    modal run modal_app/collect_on_modal.py --mode mock-smoke
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import List, Optional, Tuple

import modal

APP_NAME = "trackmania-diamond-collect"
VOLUME_NAME = "trackmania-diamond-vol"
VOL_MOUNT_POSIX = "/vol"
REMOTE_REPO_POSIX = "/opt/tm_wm"
LINESIGHT_POSIX = "/opt/linesight"

VOL_MOUNT = Path("/vol")
WINE_VOL_DIR = VOL_MOUNT / "wine_tmnf"
INSTALLERS_DIR = VOL_MOUNT / "installers"
REMOTE_REPO_DIR = Path("/opt/tm_wm")
LINESIGHT_DIR = Path("/opt/linesight")

TMNF_INSTALLER_URL = "https://nadeo-download.cdn.ubi.com/trackmaniaforever/tmnationsforever_setup.exe"
TMUF_PATCH_URL = "http://files2.trackmaniaforever.com/TmUnitedForever_Update_2010-03-15_Setup.exe"

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

tmnf_wine_image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .env(
        {
            "DEBIAN_FRONTEND": "noninteractive",
            "WINEDEBUG": "-all",
            "WINEARCH": "win64",
            "WINEDLLOVERRIDES": "mscoree,mshtml=",
            "GALLIUM_DRIVER": "llvmpipe",
            "LP_NUM_THREADS": "4",
        }
    )
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends "
        "ca-certificates curl wget git unzip xz-utils cabextract psmisc procps "
        "xvfb fluxbox x11vnc novnc websockify xdotool xterm "
        "libgl1 libglx-mesa0 libglu1-mesa "
        "libx11-6 libxext6 libxrender1 libxrandr2 libxcursor1 libxi6 libxinerama1 "
        "libxcomposite1 libxfixes3 libxxf86vm1 libfreetype6 libfontconfig1 "
        "libasound2 libpulse0 libgnutls30 "
        "&& rm -rf /var/lib/apt/lists/*",
        "bash -euo pipefail -c '"
        'URL=$(curl -fsSL https://api.github.com/repos/Kron4ek/Wine-Builds/releases/latest | grep -o "https://[^\\"]*amd64-wow64\\.tar\\.xz" | head -n 1) && '
        'test -n "$URL" && '
        'echo "Downloading WoW64 Wine: $URL" && '
        'curl -fsSL "$URL" -o /tmp/wine-wow64.tar.xz && '
        "mkdir -p /opt/wine-wow64 && "
        "tar -xf /tmp/wine-wow64.tar.xz --strip-components=1 -C /opt/wine-wow64 && "
        "rm -f /tmp/wine-wow64.tar.xz && "
        "ln -sf /opt/wine-wow64/bin/wine /usr/local/bin/wine && "
        "ln -sf /opt/wine-wow64/bin/wineserver /usr/local/bin/wineserver && "
        "ln -sf /opt/wine-wow64/bin/wineboot /usr/local/bin/wineboot && "
        "ln -sf /opt/wine-wow64/bin/winecfg /usr/local/bin/winecfg && "
        "([ -e /opt/wine-wow64/bin/regedit ] && ln -sf /opt/wine-wow64/bin/regedit /usr/local/bin/regedit || true) && "
        "wine --version'",
    )
    .pip_install(
        "numpy==1.26.0",
        "opencv-python-headless==4.10.0.84",
        "h5py==3.11.0",
        "PyYAML>=6.0",
    )
    .run_commands(
        f"git clone --depth 1 https://github.com/Linesight-RL/linesight.git {LINESIGHT_POSIX}"
    )
    .add_local_dir(REPO_ROOT / "configs", remote_path=f"{REMOTE_REPO_POSIX}/configs")
    .add_local_dir(REPO_ROOT / "src", remote_path=f"{REMOTE_REPO_POSIX}/src")
    .add_local_dir(REPO_ROOT / "tmi_plugins", remote_path=f"{REMOTE_REPO_POSIX}/tmi_plugins")
)


def _sync_tmi_plugins(wine_prefix: Path) -> None:
    """Copy Python_Link.as and Physics_Mod.as into every Wine user's TMInterface/Plugins folder."""
    python_link = LINESIGHT_DIR / "trackmania_rl" / "tmi_interaction" / "Python_Link.as"
    physics_mod = REMOTE_REPO_DIR / "tmi_plugins" / "Physics_Mod.as"

    users_dir = wine_prefix / "drive_c" / "users"
    target_roots: List[Path] = []
    if users_dir.exists():
        for user_dir in users_dir.iterdir():
            if user_dir.is_dir() and user_dir.name.lower() != "public":
                target_roots.append(user_dir / "Documents" / "TMInterface" / "Plugins")
                target_roots.append(user_dir / "My Documents" / "TMInterface" / "Plugins")
    if not target_roots:
        target_roots.append(wine_prefix / "drive_c" / "users" / "root" / "Documents" / "TMInterface" / "Plugins")

    for plugins_dir in target_roots:
        plugins_dir.mkdir(parents=True, exist_ok=True)
        if python_link.exists():
            shutil.copy2(python_link, plugins_dir / "Python_Link.as")
        if physics_mod.exists():
            shutil.copy2(physics_mod, plugins_dir / "Physics_Mod.as")


def _find_tmloader_exe(wine_prefix: Path, local_tmloader: Optional[Path] = None) -> Optional[Path]:
    """Locate TMLoader.exe anywhere inside the cloned Wine prefix or local /tmp/tmloader."""
    candidates = list(wine_prefix.rglob("TMLoader.exe"))
    if local_tmloader is not None and local_tmloader.exists():
        candidates.extend(local_tmloader.rglob("TMLoader.exe"))
    return candidates[0] if candidates else None


def _track_to_gbx_name(track_name: str) -> str:
    """Normalize 'A01-Race' -> 'A01-Race.Challenge.Gbx' for TMInterface `map` command."""
    if track_name.lower().endswith(".gbx"):
        return track_name
    return f"{track_name}.Challenge.Gbx"


@app.function(
    image=tmnf_wine_image,
    cpu=8.0,
    memory=16384,
    timeout=3600,
    volumes={VOL_MOUNT_POSIX: volume},
)
def setup_tmnf_interactive(setup_minutes: int = 55) -> str:
    """Launch a browser-accessible noVNC desktop on Modal for 1-time TMNF + TMLoader setup."""
    WINE_VOL_DIR.mkdir(parents=True, exist_ok=True)
    INSTALLERS_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["WINEPREFIX"] = str(WINE_VOL_DIR)
    env["WINEARCH"] = "win64"
    env["WINEDLLOVERRIDES"] = "mscoree,mshtml="
    env["DISPLAY"] = ":99"

    # 1. Download official TMNF installer + 2.11.26 update patch onto /vol/installers (cached)
    tmnf_exe = INSTALLERS_DIR / "tmnationsforever_setup.exe"
    patch_exe = INSTALLERS_DIR / "TmUnitedForever_Update_2010-03-15_Setup.exe"
    if not tmnf_exe.exists():
        print("[setup] Downloading official TMNF installer (~500 MB)...", flush=True)
        subprocess.run(["wget", "-q", "-O", str(tmnf_exe), TMNF_INSTALLER_URL], check=True)
    if not patch_exe.exists():
        print("[setup] Downloading TMNF 2.11.26 patch...", flush=True)
        subprocess.run(["wget", "-q", "-O", str(patch_exe), TMUF_PATCH_URL], check=False)

    # 2. Initialize 64-bit WoW64 Wine prefix (clear stale win32 prefix if present) & pre-stage plugins
    system_reg = WINE_VOL_DIR / "system.reg"
    if system_reg.exists() and "#arch=win32" in system_reg.read_text(errors="ignore"):
        print("[setup] Removing stale win32 Wine prefix on /vol/wine_tmnf for win64 WoW64...", flush=True)
        shutil.rmtree(WINE_VOL_DIR)
        WINE_VOL_DIR.mkdir(parents=True, exist_ok=True)
    print("[setup] Initializing Wine prefix on /vol/wine_tmnf ...", flush=True)
    boot_env = {k: v for k, v in env.items() if k != "DISPLAY"}
    subprocess.run(["wineboot", "-u"], env=boot_env, check=False)
    subprocess.run(["wineserver", "-w"], env=boot_env, check=False)
    _sync_tmi_plugins(WINE_VOL_DIR)

    # 3. Create a one-command finish helper inside the VNC terminal
    done_flag = Path("/tmp/tmnf_setup_done")
    if done_flag.exists():
        done_flag.unlink()
    finish_bin = Path("/usr/local/bin/finish-setup")
    finish_bin.write_text("#!/bin/sh\ntouch /tmp/tmnf_setup_done\necho 'Saving to Modal Volume...'\n")
    finish_bin.chmod(0o755)

    readme_txt = INSTALLERS_DIR / "SETUP_STEPS.txt"
    readme_txt.write_text(
        "=== 1-TIME TMNF + TMINTERFACE MODAL SETUP ===\n\n"
        "In the xterm window inside this browser desktop, run:\n"
        "  1) wine /vol/installers/tmnationsforever_setup.exe\n"
        "     (Click Next -> Install; do NOT launch at the end)\n"
        "  2) wine /vol/installers/TmUnitedForever_Update_2010-03-15_Setup.exe\n"
        "     (Updates TmForever.exe to 2.11.26 required by TMInterface)\n"
        "  3) Download TrackMania ModLoader (.zip) inside the terminal:\n"
        "      Visit https://donadigo.com/tminterface/installation or wget the ModLoader zip\n"
        "      into /vol/tmloader, unzip it, and run: wine /vol/tmloader/TMLoader.exe\n"
        "  4) In TMLoader:\n"
        "     - Point it to C:\\Program Files (x86)\\TmNationsForever\\TmForever.exe\n"
        "     - Install & check 'TMInterface', then click Play on the 'default' profile.\n"
        "  5) In TMNF:\n"
        "     - Create an OFFLINE profile (any nickname), disable fullscreen (Windowed 640x480),\n"
        "       and open A01-Race once to confirm TMInterface loads.\n"
        "     - Close TMNF & TMLoader.\n"
        "  6) Type `finish-setup` in the xterm window to save everything permanently!\n"
    )

    # 4. Boot Xvfb + Fluxbox + x11vnc + noVNC and expose secure HTTPS tunnel
    xvfb = subprocess.Popen(
        ["Xvfb", ":99", "-screen", "0", "1280x800x24", "+extension", "GLX", "+render", "-noreset"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.5)
    fluxbox = subprocess.Popen(
        ["fluxbox"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    xterm = subprocess.Popen(
        [
            "xterm",
            "-geometry",
            "110x32+40+40",
            "-e",
            "bash -c 'cat /vol/installers/SETUP_STEPS.txt; echo; exec bash'",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    x11vnc = subprocess.Popen(
        ["x11vnc", "-display", ":99", "-forever", "-shared", "-nopw", "-quiet", "-rfbport", "5900"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    websockify = subprocess.Popen(
        ["websockify", "--web=/usr/share/novnc", "6080", "localhost:5900"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)

    deadline = time.time() + setup_minutes * 60
    try:
        with modal.forward(6080) as tunnel:
            vnc_url = f"{tunnel.url}/vnc.html?autoconnect=true&resize=scale"
            print("\n" + "=" * 78, flush=True)
            print("OPEN THIS URL IN YOUR BROWSER TO COMPLETE 1-TIME TMNF SETUP:", flush=True)
            print(f"  {vnc_url}", flush=True)
            print("When finished inside the browser desktop, type `finish-setup` in xterm.", flush=True)
            print("=" * 78 + "\n", flush=True)

            while time.time() < deadline and not done_flag.exists():
                time.sleep(5.0)
    finally:
        for proc in (websockify, x11vnc, xterm, fluxbox):
            proc.terminate()
        subprocess.run(["wineserver", "-k"], env=env, check=False)
        xvfb.terminate()
        _sync_tmi_plugins(WINE_VOL_DIR)
        (WINE_VOL_DIR / ".setup_complete").write_text("ok\n")
        volume.commit()
        print("[setup] Committed /vol/wine_tmnf to Modal Volume!", flush=True)

    return str(WINE_VOL_DIR)


def _connect_and_load_map(
    collector: "object",
    track_gbx: str,
    port: int,
    env: dict,
    boot_timeout_s: int = 90,
) -> None:
    """Wait for Python_Link.as TCP socket, load target track from Main Menu, and start race."""
    sys.path.insert(0, str(REMOTE_REPO_DIR))
    from src.tmi_collector import TMI2MessageType, _recv_exact

    deadline = time.time() + boot_timeout_s
    sock: Optional[socket.socket] = None
    last_err: Optional[Exception] = None
    while time.time() < deadline:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(15.0)
            s.connect(("127.0.0.1", port))
            sock = s
            break
        except OSError as exc:
            last_err = exc
            time.sleep(1.5)

    if sock is None:
        raise TimeoutError(f"TMInterface did not open port {port} within {boot_timeout_s}s: {last_err}")

    collector.sock = sock  # type: ignore[attr-defined]
    cfg = collector.cfg  # type: ignore[attr-defined]

    # 1. Complete SC_ON_CONNECT_SYNC handshake first if Python_Link.as sends it on accept
    sock.settimeout(5.0)
    try:
        first_msg = struct.unpack("i", _recv_exact(sock, 4))[0]
        if first_msg == TMI2MessageType.SC_ON_CONNECT_SYNC:
            sock.sendall(struct.pack("i", int(TMI2MessageType.SC_ON_CONNECT_SYNC)))
        elif first_msg == TMI2MessageType.SC_RUN_STEP_SYNC:
            _recv_exact(sock, 4)
            sock.sendall(struct.pack("i", int(TMI2MessageType.SC_RUN_STEP_SYNC)))
    except socket.timeout:
        pass
    sock.settimeout(15.0)

    # 2. Issue `map <track>.Challenge.Gbx` so TMNF loads the track straight from the Main Menu
    map_cmd = f"map {track_gbx}".encode("utf-8")
    sock.sendall(struct.pack("ii", int(TMI2MessageType.C_EXECUTE_COMMAND), len(map_cmd)) + map_cmd)

    # 3. Configure step period, game speed, prevent finish, and frame capture resolution
    sock.sendall(struct.pack("ii", int(TMI2MessageType.C_SET_ON_STEP_PERIOD), int(cfg.step_period_ms)))
    sock.sendall(struct.pack("if", int(TMI2MessageType.C_SET_SPEED), float(cfg.game_speed)))
    sock.sendall(struct.pack("i", int(TMI2MessageType.C_PREVENT_SIMULATION_FINISH)))
    sock.sendall(
        struct.pack("iii", int(TMI2MessageType.C_REQUEST_FRAME), int(cfg.frame_width), int(cfg.frame_height))
    )

    # 4. Pump messages & tap Return via xdotool until SC_RUN_STEP_SYNC ticks on the loaded map
    map_deadline = time.time() + 60.0
    last_enter = 0.0
    while time.time() < map_deadline:
        if time.time() - last_enter > 3.0:
            subprocess.run(["xdotool", "key", "Return"], env=env, check=False)
            last_enter = time.time()
        try:
            msg_type = struct.unpack("i", _recv_exact(sock, 4))[0]
        except socket.timeout:
            continue

        if msg_type == TMI2MessageType.SC_ON_CONNECT_SYNC:
            sock.sendall(struct.pack("i", int(TMI2MessageType.SC_ON_CONNECT_SYNC)))
            sock.sendall(struct.pack("ii", int(TMI2MessageType.C_EXECUTE_COMMAND), len(map_cmd)) + map_cmd)
        elif msg_type == TMI2MessageType.SC_RUN_STEP_SYNC:
            _recv_exact(sock, 4)
            sock.sendall(struct.pack("i", int(TMI2MessageType.SC_RUN_STEP_SYNC)))
            print(f"[worker] Track '{track_gbx}' loaded and simulation stepping!", flush=True)
            return
        elif msg_type == TMI2MessageType.SC_REQUESTED_FRAME_SYNC:
            _recv_exact(sock, int(cfg.frame_width) * int(cfg.frame_height) * 4)
            sock.sendall(struct.pack("i", int(TMI2MessageType.SC_REQUESTED_FRAME_SYNC)))
        elif msg_type == TMI2MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC:
            _recv_exact(sock, 8)
            sock.sendall(struct.pack("i", int(TMI2MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC)))
        elif msg_type == TMI2MessageType.SC_LAP_COUNT_CHANGED_SYNC:
            _recv_exact(sock, 4)
            sock.sendall(struct.pack("i", int(TMI2MessageType.SC_LAP_COUNT_CHANGED_SYNC)))

    raise TimeoutError(f"Connected to TMInterface, but track '{track_gbx}' never started stepping.")


@app.function(
    image=tmnf_wine_image,
    cpu=4.0,
    memory=8192,
    timeout=43200,  # 12h max per worker
    volumes={VOL_MOUNT_POSIX: volume},
)
def collect_worker(
    worker_id: int,
    num_episodes: int,
    start_episode: int,
    track_name: str = "A01-Race",
    raw_dir: str = "raw_hdf5",
    episode_length: int = 1000,
    game_speed: float = 3.0,
    seed: int = 42,
    backend: str = "tmi2",
) -> int:
    """Isolated cloud worker: copies Wine prefix to local SSD, boots headless TMNF, saves HDF5s."""
    sys.path.insert(0, str(REMOTE_REPO_DIR))
    import numpy as np
    from src.tmi_collector import (
        MockTMNFCollector,
        PhysicsSampler,
        TMI2SocketCollector,
        build_policy_scheduler,
        load_config,
        write_episode_hdf5,
    )

    cfg = load_config(REMOTE_REPO_DIR / "configs" / "collect_default.yaml")
    cfg.track_name = track_name
    cfg.output_dir = VOL_MOUNT / "data" / raw_dir
    cfg.num_episodes = num_episodes
    cfg.episode_length = episode_length
    cfg.game_speed = game_speed
    cfg.tmi_backend = backend
    cfg.tmi_port = 8477  # Isolated per Modal container!

    replays_on_vol = VOL_MOUNT / "data" / "replays_txt"
    if replays_on_vol.exists():
        cfg.replay_inputs_dir = replays_on_vol

    worker_dir = cfg.output_dir / f"worker_{worker_id:02d}"
    worker_dir.mkdir(parents=True, exist_ok=True)

    scheduler = build_policy_scheduler(cfg)
    physics_sampler = PhysicsSampler(cfg.physics_variation)
    rng = np.random.default_rng(seed + worker_id * 10_000)

    # Fast synthetic mode for smoke-testing the Modal pipeline without TMNF installed
    if backend == "mock":
        mock = MockTMNFCollector(cfg, seed=seed + worker_id)
        written = 0
        for i in range(num_episodes):
            ep_idx = start_episode + i
            out_path = worker_dir / f"ep_{ep_idx:06d}.hdf5"
            if out_path.exists():
                written += 1
                continue
            policy = scheduler.sample_policy(rng)
            p_init, p_switch = physics_sampler.sample_episode_schedule(cfg.episode_length, rng)
            frames, actions, states = mock.collect_episode(policy, physics_init=p_init, physics_switch=p_switch)
            write_episode_hdf5(
                out_path=out_path,
                frames_bgr=frames,
                actions=actions,
                states=states if cfg.record_telemetry else None,
                metadata={"track_name": cfg.track_name, "policy_name": policy.name, "worker_id": worker_id},
            )
            written += 1
        volume.commit()
        return written

    # Real headless TMNF under Wine + Xvfb
    volume.reload()
    if not (WINE_VOL_DIR / "drive_c").exists():
        raise RuntimeError(
            "TMNF Wine prefix not found at /vol/wine_tmnf! Run 1-time setup first:\n"
            "  modal run modal_app/collect_on_modal.py --mode setup"
        )

    local_wine = Path("/tmp/wine_tmnf")
    if local_wine.exists():
        shutil.rmtree(local_wine)
    print(f"[worker {worker_id}] Cloning /vol/wine_tmnf -> /tmp/wine_tmnf ...", flush=True)
    shutil.copytree(WINE_VOL_DIR, local_wine, symlinks=True)
    _sync_tmi_plugins(local_wine)

    local_tmloader = Path("/tmp/tmloader")
    if local_tmloader.exists():
        shutil.rmtree(local_tmloader)
    if (VOL_MOUNT / "tmloader").exists():
        shutil.copytree(VOL_MOUNT / "tmloader", local_tmloader, symlinks=True)

    tmloader_exe = _find_tmloader_exe(local_wine, local_tmloader)
    if tmloader_exe is None:
        raise FileNotFoundError(
            "TMLoader.exe not found inside /vol/wine_tmnf or /vol/tmloader. "
            "Complete Step 3 of `modal run modal_app/collect_on_modal.py --mode setup`."
        )

    env = os.environ.copy()
    env["WINEPREFIX"] = str(local_wine)
    env["WINEARCH"] = "win64"
    env["WINEDLLOVERRIDES"] = "mscoree,mshtml="
    env["DISPLAY"] = ":99"

    xvfb = subprocess.Popen(
        ["Xvfb", ":99", "-screen", "0", "640x480x24", "+extension", "GLX", "+render", "-noreset"]
    )
    time.sleep(1.5)
    fluxbox = subprocess.Popen(["fluxbox"], env=env)

    def _spawn_tmnf() -> Tuple[subprocess.Popen, TMI2SocketCollector]:
        cmd = [
            "wine",
            str(tmloader_exe),
            "run",
            "TmForever",
            "default",
            f'/configstring=set custom_port {cfg.tmi_port}',
        ]
        print(f"[worker {worker_id}] Launching TMNF: {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, cwd=str(tmloader_exe.parent), env=env)
        col = TMI2SocketCollector(cfg, seed=seed + worker_id)
        _connect_and_load_map(col, _track_to_gbx_name(cfg.track_name), cfg.tmi_port, env)
        return proc, col

    tmnf_proc: Optional[subprocess.Popen] = None
    collector: Optional[TMI2SocketCollector] = None
    written = 0
    t0 = time.time()

    try:
        for i in range(num_episodes):
            ep_idx = start_episode + i
            out_path = worker_dir / f"ep_{ep_idx:06d}.hdf5"
            if out_path.exists():
                written += 1
                continue

            for attempt in range(3):
                try:
                    if collector is None or collector.sock is None:
                        tmnf_proc, collector = _spawn_tmnf()
                    policy = scheduler.sample_policy(rng)
                    p_init, p_switch = physics_sampler.sample_episode_schedule(cfg.episode_length, rng)
                    frames, actions, states = collector.collect_episode(
                        policy, physics_init=p_init, physics_switch=p_switch
                    )
                    write_episode_hdf5(
                        out_path=out_path,
                        frames_bgr=frames,
                        actions=actions,
                        states=states if cfg.record_telemetry else None,
                        metadata={
                            "track_name": cfg.track_name,
                            "policy_name": policy.name,
                            "step_period_ms": cfg.step_period_ms,
                            "episode_length": cfg.episode_length,
                            "frame_height": cfg.frame_height,
                            "frame_width": cfg.frame_width,
                            "worker_id": worker_id,
                            "gravity_scale_init": p_init.gravity_scale,
                            "speed_scale_init": p_init.speed_scale,
                            "mid_episode_physics_switch": p_switch is not None,
                        },
                    )
                    written += 1
                    break
                except Exception as exc:
                    print(f"[worker {worker_id}] Episode {ep_idx} attempt {attempt + 1} failed: {exc}", flush=True)
                    if collector is not None:
                        collector.close()
                        collector = None
                    if tmnf_proc is not None:
                        tmnf_proc.kill()
                        tmnf_proc = None
                    subprocess.run(["wineserver", "-k"], env=env, check=False)
                    time.sleep(2.0)
                    if attempt == 2:
                        raise

            if written % 10 == 0:
                volume.commit()
                elapsed = time.time() - t0
                print(
                    f"[worker {worker_id}] Committed {written}/{num_episodes} episodes ({elapsed:.0f}s)",
                    flush=True,
                )
    finally:
        if collector is not None:
            collector.close()
        if tmnf_proc is not None:
            tmnf_proc.terminate()
        subprocess.run(["wineserver", "-k"], env=env, check=False)
        fluxbox.terminate()
        xvfb.terminate()
        volume.commit()

    return written


@app.local_entrypoint()
def main(
    mode: str = "collect",
    workers: int = 10,
    total_episodes: int = 1800,
    episode_length: int = 1000,
    track_name: str = "A01-Race",
    raw_dir: str = "raw_hdf5",
    game_speed: float = 3.0,
    setup_minutes: int = 55,
    seed: int = 42,
) -> None:
    if mode == "setup":
        out = setup_tmnf_interactive.remote(setup_minutes=setup_minutes)
        print(f"Setup complete! Persisted Wine prefix at: {out}")
    elif mode in ("collect", "mock-smoke"):
        backend = "mock" if mode == "mock-smoke" else "tmi2"
        if mode == "mock-smoke":
            workers = 2
            total_episodes = 8
            episode_length = 1000
        per_worker = (total_episodes + workers - 1) // workers
        args_list = [
            (
                w,
                min(per_worker, max(0, total_episodes - w * per_worker)),
                w * per_worker,
                track_name,
                raw_dir,
                episode_length,
                game_speed,
                seed,
                backend,
            )
            for w in range(workers)
            if w * per_worker < total_episodes
        ]
        print(
            f"Launching {len(args_list)} parallel Modal '{backend}' collector workers "
            f"({total_episodes} total episodes -> /vol/data/{raw_dir})..."
        )
        counts = list(collect_worker.starmap(args_list))
        print(f"Done! Collected {sum(counts)} episodes across {len(counts)} workers on '{VOLUME_NAME}'.")
    else:
        raise ValueError(f"Unknown mode {mode!r}. Expected 'setup', 'collect', or 'mock-smoke'.")
