# Trackmania Playable World Model (DIAMOND)

End-to-end pipeline to collect diverse **Trackmania Nations Forever (TMNF)** gameplay data and train a **playable single-track diffusion world model** with [`eloialonso/diamond`](https://github.com/eloialonso/diamond/tree/csgo) on **4× NVIDIA H100 GPUs in Modal**.

---

## 2-Command Quickstart (Windows + RTX 5070 → Modal 4× H100)

```powershell
# 1. One-time Windows setup (~3 min): downloads TMNF + 2.11.26 patch, installs TMInterface plugins, opens TMLoader page
.\scripts\setup_tmnf_windows.ps1

# 2. Hands-free end-to-end run: spawns 4 TMNF windows, auto-loads A01-Race, collects 1,800 episodes (~2-3.5h),
#    uploads to Modal, builds the DIAMOND dataset remotely, and launches 4x H100 training (--detach)
.\scripts\run_all_local.ps1
```

Or run collection and Modal training separately:
```powershell
.\scripts\collect_parallel.ps1 -Workers 4 -TotalEpisodes 1800
.\scripts\train_on_modal.ps1 -RunName a01_proto -Preset proto -Epochs 300 -RemoteBuild
```

Check training progress or download your trained model to play locally:
```powershell
modal run modal_app/train_diamond.py --mode status --run-name a01_proto
modal volume get trackmania-diamond-vol /runs/a01_proto/checkpoints/agent.pt .\agent.pt
```

> **Linux / macOS:** Use `./scripts/train_on_modal.sh a01_proto proto 300` (set `REMOTE_BUILD=1` to build `low_res` remotely on Modal CPU).

---

## Time, Storage & Modal Cost Estimates

| Preset | Dataset Target | Collection Time (4× TMNF @ 3–4×) | Storage (Uncompressed HDF5) | Training Time (4× H100 Modal) | Est. Modal Cost* |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`proto`** (~160M params) | **30 h** (1,800 eps / 1.8M frames) | ~2–3.5 h | ~225 GB | **~6–10 hours** | **~\$105–\$175** |
| **`full`** (381M CS:GO-scale) | **80 h** (5,000 eps / 5.0M frames) | ~5–8 h | ~600 GB | **~31–38 hours** *(auto-resumes)* | **~\$545–\$668** |

*\*Based on Modal H100 billing (\$0.001097/sec/GPU ≈ \$15.80/hr for 4× H100) plus 16 CPU cores + 128 GiB RAM (~\$1.78/hr). Modal Starter includes \$30/mo free credits.*

---

## Why TMNF + TMInterface + Controllable Physics?

- **Highest data throughput:** TMNF (2008) is free, ~500 MB, and runs **4–8 parallel instances** at **3×–4× game speed** on a single Windows PC (CPU-bound, not GPU-bound).
- **Exact DIAMOND `csgo` format:**
  - **Resolution:** `150×280` RGB (`full_res`, stored BGR in HDF5) and `30×56` RGB (`low_res`, exact 5× upsampler factor).
  - **Frame rate:** `16.67 Hz` (`60 ms` = 6 TMNF physics ticks, closely matching DIAMOND CS:GO's 16 Hz).
  - **Episode length:** `1000` steps (~60 s) — drop-in compatible with DIAMOND's `CSGOHdf5Dataset`.
  - **6-dim physics-conditioned action space (`num_actions: 6`):** `[gas, brake, left, right, gravity_scale, speed_scale]`.
- **Controllable physics without blurriness:** `tmi_plugins/Physics_Mod.as` injects per-tick gravity (`0.4×–2.0×`) and speed/drag (`0.6×–1.5×`) inside TMNF while logging the exact `(gravity_scale, speed_scale)` into every frame's action vector (`50%` native `1.0/1.0` physics + `50%` varied + `25%` mid-episode switches). At play time, press **`[` / `]`** (gravity), **`-` / `=`** (speed), and **`0`** (reset) to change physics live inside the world model.
- **Diverse state coverage (critical for playability):** Leaderboard replays alone cause playable world models to collapse as soon as a human steers off-line. `configs/collect_default.yaml` automatically mixes:
  - **45% `noisy_replay`** — replays expert TMInterface `.txt` scripts from `data/replays_txt/` and branches off into exploration at random timestamps.
  - **35% `sticky_explorer`** — smooth correlated driving holds (curves, drifts, off-track grass/dirt, wall hits).
  - **20% `crash_and_reverse`** — deliberate braking, reversing, 3-point turns, and wall impacts.

---

## Repository Structure

```text
├── configs/
│   ├── collect_default.yaml         # TMNF collector settings & policy mix
│   ├── diamond_trackmania.yaml      # DIAMOND env config (num_actions: 6, 150x280)
│   ├── agent_trackmania_proto.yaml  # ~160M-param 1-track prototype UNet
│   └── agent_trackmania_full.yaml   # 381M-param CS:GO-scale UNet
├── modal_app/
│   └── train_diamond.py             # Modal 4x H100 DDP trainer + remote dataset builder
├── scripts/
│   ├── setup_tmnf_windows.ps1       # 1-time TMNF + 2.11.26 patch + TMInterface plugins bootstrap
│   ├── run_all_local.ps1            # 1-command hands-free TMNF launch -> collect -> Modal 4x H100 train
│   ├── collect_parallel.ps1         # Spawns N parallel TMNF collector workers
│   ├── train_on_modal.ps1           # One-command Windows Modal launcher
│   └── train_on_modal.sh            # One-command Linux/macOS Modal launcher
├── src/
│   ├── actions.py                   # 6-dim physics-conditioned action space + 12 presets
│   ├── policies.py                  # NoisyReplay, StickyExplorer, CrashAndReverse, RL hook
│   ├── telemetry.py                 # TMInterface physics/state telemetry helpers
│   ├── tmi_collector.py             # TMNF + TMInterface RGB+action HDF5 collector
│   ├── build_diamond_dataset.py     # Converts raw HDF5 -> DIAMOND full_res + low_res
│   ├── verify_dataset.py            # Sanity checks shapes, action balance, contact sheet
│   └── diamond_patch/
│       └── trackmania_keymap.py     # WASD / Arrow + live physics keymap for DIAMOND play
├── tmi_plugins/
│   └── Physics_Mod.as               # TMInterface AngelScript plugin for gravity/speed scaling
└── tests/
    └── test_pipeline.py             # End-to-end synthetic pipeline verification
```

---

## Detailed Setup

### 1. Local Environment
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Test the Pipeline Without Trackmania Installed
Run a fast synthetic smoke test (mock collector → DIAMOND formatter → verifier):
```bash
python -m src.tmi_collector --backend mock --output-dir data/mock_raw --num-episodes 4 --episode-length 50
python -m src.build_diamond_dataset --input-dir data/mock_raw --out-dir data/mock_diamond
python -m src.verify_dataset --dataset-dir data/mock_diamond --contact-sheet data/mock_contact_sheet.png
```

### 3. Collect Real TMNF Data

> **Why data collection runs on Windows (or a real Linux VM) instead of Modal:**  
> Modal containers run on **gVisor (`4.19.0-gvisor`)**, which does not support 32-bit x86 `set_thread_area` (`ENOSYS`), `modify_ldt` (`EPERM`), or ia32 `int 0x80` syscalls. Because `TmForever.exe` and `TMInterface` are 32-bit Windows binaries, Wine (both WoW64 and `qemu-i386` + `wine32`) cannot execute them inside Modal containers. Collect gameplay natively on Windows (fastest, \$0 cloud cost) or on a VM with a real Linux/Windows kernel, then upload to Modal for dataset building and 4× H100 training (which is pure 64-bit PyTorch).

1. Install **Trackmania Nations Forever** (free on Steam or standalone) and **TMInterface 2.1.4** with Linesight's `Python_Link.as` plugin ([Linesight docs](https://linesight-rl.github.io/linesight/build/html/)).
2. Copy [`tmi_plugins/Physics_Mod.as`](tmi_plugins/Physics_Mod.as) into `%USERPROFILE%\Documents\TMInterface\Plugins\`.
3. Open 4–8 TMNF instances on your target track (e.g., `A01-Race`) listening on ports `8477`, `8478`, `8479`, …
4. *(Recommended)* Drop 1–20 expert TMInterface `.txt` input scripts for that track into `data/replays_txt/`.
5. Run `.\scripts\collect_parallel.ps1 -Workers 4 -TotalEpisodes 1800`.

### 4. Train on Modal 4× H100
- **Auto-resume:** Modal's max container timeout is 24 hours. `modal_app/train_diamond.py` commits checkpoints to `trackmania-diamond-vol` every 15 minutes and on exit; re-running the exact same command with the same `--run-name` automatically resumes from `checkpoints/state.pt`.
- **Weights & Biases (optional):** Set `$env:WANDB_API_KEY` locally and pass `-WandbProject my-tm-wm` to `train_on_modal.ps1`.

### 5. Play Locally on Your RTX 5070
```bash
git clone https://github.com/eloialonso/diamond.git
cd diamond
git checkout csgo
```
1. Copy `configs/diamond_trackmania.yaml` → `<diamond>/config/env/trackmania.yaml`.
2. Wire `src/diamond_patch/trackmania_keymap.py` into DIAMOND's interactive play loop for WASD / Arrow controls.
3. Load your downloaded `agent.pt` and run `python src/play.py --compile` (~10–15+ FPS on an RTX 5070).
