# Trackmania Playable World Model (DIAMOND + GRU)

End-to-end pipeline to collect diverse, physics-conditioned **Trackmania Nations Forever (TMNF)** gameplay data on Windows, train **playable world models** on **Modal GPUs** — both a **DIAMOND diffusion world model** ([`eloialonso/diamond`](https://github.com/eloialonso/diamond/tree/csgo)) and an **action-conditioned GRU baseline** — and drive them live in the browser with real-time **gravity** and **speed** controls.

---

## Results (`a01_proto` on A01-Race)

### 24-Step Autoregressive Rollout

![A01-Race Autoregressive Rollout](demo_rollout_a01_proto.png)

> Full rollout video: [`demo_rollout_a01_proto.mp4`](demo_rollout_a01_proto.mp4)

### Validation Loss Curve (Epochs 5–43)

![A01-Race Validation Loss Curve](loss_curve_a01_proto.png)

| Epoch | `denoiser/val_loss` | `upsampler/val_loss` |
| :---: | :---: | :---: |
| 5 | 0.1561 | 0.0593 |
| 15 | 0.0969 | 0.0414 |
| 30 | 0.0849 | 0.0346 |
| **43** | **0.0748** | **0.0310** |

Raw evaluation records: [`eval_curve_a01_proto.jsonl`](eval_curve_a01_proto.jsonl)

---

## Quickstart

### 1. One-Time Windows Setup (~3 min)
Downloads TMNF + 2.11.26 patch, installs TMInterface AngelScript plugins (`Physics_Mod.as` & `Python_Link.as`), and opens the TMLoader page:
```powershell
.\scripts\setup_tmnf_windows.ps1
```

### 2. Fetch Real Human Replays from TMNF-Exchange (Recommended)
Downloads keyboard-only `.Replay.gbx` files for `A01-Race` (track ID `2233`) and converts them to 10 ms-aligned TMInterface `.txt` scripts under `tools/replays_txt/`:
```powershell
python -m src.fetch_replays --tmx-track-id 2233 --count 200 --out-dir tools/replays_txt
```

### 3. Collect Gameplay Data Locally (4 Parallel TMNF Windows)
Spawns 4 TMNF instances, auto-loads `A01-Race`, collects 1,800 episodes (~30 h / 1.8M frames, resume-safe with 60s stall recovery), and optionally kicks off Modal training:
```powershell
# Full hands-free collect -> upload -> Modal train
.\scripts\run_all_local.ps1

# Or collect only (with manual map selection, as saved in command.bat)
.\scripts\run_all_local.ps1 -Workers 4 -TotalEpisodes 1800 -ManualMap -SkipTrain
```

### 4. Train on Modal (`H100:2` Default — Zero Local Disk Transfer Option)
Upload directly from local disk, or sync **cloud-to-cloud from OneDrive → Modal** (`0 GB` local disk overhead):
```powershell
# Option A: Cloud-to-cloud OneDrive -> Modal via rclone (one-time OAuth setup)
.\scripts\setup_onedrive_rclone.ps1
.\scripts\train_on_modal.ps1 -FromOneDrive -RunName a01_proto -Gpu H100:2 -Epochs 300

# Option B: Direct upload from local data/raw_hdf5
.\scripts\train_on_modal.ps1 -RunName a01_proto -Gpu H100:2 -Epochs 300
```

> **Linux / macOS:** Use `./scripts/train_on_modal.sh a01_proto proto 300` (set `REMOTE_BUILD=1` to build `low_res` remotely on Modal CPU).

### 5. Play Live in Your Browser (Modal L4 GPU)
Deploy the interactive WebSocket driving UI (`modal_app/play_diamond.py` + `modal_app/play_ui.html`) with live **DIAMOND / GRU** switching and **Gravity / Speed** sliders:
```powershell
modal deploy modal_app/play_diamond.py
```

---

## Modal GPU Presets, Time, Storage & Cost Estimates

### Model Presets

| Preset | Architecture | Dataset Target | Collection Time (4× TMNF @ 3–4×) | Storage (Raw HDF5) | Training Time | Est. Modal Cost |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **DIAMOND `proto`** | ~160M-param EDM UNet + 5× Upsampler | **30 h** (1,800 eps / 1.8M frames) | ~2–3.5 h | ~225 GB | **~7–9 h** (`H100:2`) | **~\$60–\$76** |
| **DIAMOND `full`** | ~381M-param CS:GO-scale UNet + 5× Upsampler | **80 h** (5,000 eps / 5.0M frames) | ~5–8 h | ~600 GB | **~31–38 h** (`H100:4`, auto-resumes) | **~\$545–\$668** |
| **GRU Baseline** | CNN Encoder/Decoder + 512-dim GRU | Same raw HDF5 episodes | — | — | **~1–3 h** (`L4`, 50 epochs) | **~\$1–\$3** |

### Supported `--gpu` Presets (`modal_app/train_diamond.py`)

| `--gpu` | Hardware | CPU / RAM | Denoiser / Upsampler Batch (× Grad Acc) | Est. Hourly Cost* |
| :--- | :--- | :---: | :---: | :---: |
| **`H100:2`** *(default)* | 2× NVIDIA H100 | 8 CPU / 64 GiB | 32 / 8 (×2 → global 128 / 32) | **~\$8.45/hr** |
| **`L40S:4`** | 4× NVIDIA L40S | 8 CPU / 64 GiB | 16 / 4 (×2 → global 128 / 32) | **~\$8.35/hr** |
| **`A100-40GB:4`** | 4× NVIDIA A100 40GB | 8 CPU / 64 GiB | 16 / 4 (×2 → global 128 / 32) | **~\$8.95/hr** |
| **`H100:4`** | 4× NVIDIA H100 | 16 CPU / 128 GiB | 16 / 4 (×2 → global 128 / 32) | **~\$17.58/hr** |
| **`L40S`** | 1× NVIDIA L40S | 4 CPU / 32 GiB | 32 / 8 (×4 → global 128 / 32) | **~\$2.23/hr** |
| **`L4`** | 1× NVIDIA L4 | 4 CPU / 32 GiB | 16 / 4 (×4 → global 128 / 32) | **~\$1.08/hr** |

*\*Modal bills GPU, CPU, and RAM separately. Modal Starter includes \$30/mo free credits.*

---

## Key Design & Features

### 1. Exact DIAMOND `csgo` Format + Controllable Physics
- **High-throughput collection:** TMNF (2008) is free, ~500 MB, and runs **4–8 parallel instances** at **3×–4× game speed** on a single Windows PC.
- **Resolution & frame rate:**
  - `150×280` RGB (`full_res`, stored BGR in HDF5) and `30×56` RGB (`low_res`, exact 5× upsampler factor).
  - `16.67 Hz` (`60 ms` = 6 TMNF physics ticks, closely matching DIAMOND CS:GO's `16 Hz`).
  - Fixed `1000`-step episodes (~60 s) — drop-in compatible with DIAMOND's `CSGOHdf5Dataset`.
- **6-dim physics-conditioned action space (`num_actions: 6`):**
  `[gas, brake, left, right, gravity_scale, speed_scale]`
  - `tmi_plugins/Physics_Mod.as` injects per-tick gravity (`0.4×–2.0×`) and speed/drag (`0.6×–1.5×`) inside TMNF while logging the exact `(gravity_scale, speed_scale)` into every frame (`50%` native `1.0/1.0` physics + `50%` varied + `25%` mid-episode switches).
  - Our Modal image patches DIAMOND's `inner_model.py` so continuous float physics scalars pass alongside binary `{0, 1}` driving controls.
- **20-dim ground-truth physics telemetry:** Stored per frame as `frame_{i}_state` (ignored by DIAMOND; available for linear probes and SAE interpretability).

### 2. Diverse State Coverage (Preventing World-Model Collapse)
Leaderboard replays alone cause playable world models to diverge the moment a player steers off-line. `configs/collect_default.yaml` mixes four policies:
- **25% `clean_replay`** — pure real human/author replays from `tools/replays_txt/` (loops cleanly across the finish line).
- **35% `noisy_replay`** — expert `.txt` replays with mild input noise and mid-run branch-offs into exploration.
- **25% `sticky_explorer`** — smooth correlated driving holds (curves, drifts, grass/dirt off-track recovery, wall hits).
- **15% `crash_and_reverse`** — deliberate braking, reversing, 3-point turns, and wall impacts.

### 3. Two World Model Architectures
- **DIAMOND Diffusion World Model** (`modal_app/train_diamond.py`, `configs/agent_trackmania_{proto,full}.yaml`): 4-frame conditioned EDM diffusion denoiser at `30×56` paired with a 5× diffusion upsampler to `150×280`.
- **GRU World Model Baseline** (`src/gru_world_model.py`, `modal_app/train_gru.py`): 5-stage CNN encoder (`150×280 → 256-d` latent), 6-dim action embedding, 512-dim GRU dynamics, and 5-stage CNN decoder trained with `L1 + 0.1 * MSE` loss on 16-step sequences.

### 4. Zero-W&B Logging, Live TensorBoard & Remote Control API
- **Automatic local logging (`src/diamond_patch/sitecustomize.py` + `local_logger.py`):** Intercepts DIAMOND's `wandb` calls across DDP ranks with no W&B account required, writing to the Modal volume under `/runs/<run_name>/`:
  - TensorBoard events: `/runs/<run_name>/tb/` (view live via `modal serve modal_app/train_diamond.py`)
  - Structured metrics: `/runs/<run_name>/metrics.jsonl` (plot locally via `scripts/plot_loss.py`)
  - Sample images: `/runs/<run_name>/samples/`
- **Remote HTTPS Control API (`scripts/call_modal_api.py`):** Standard-library CLI client for the deployed `control_api` FastAPI endpoint (`status`, `eval-curve`, `poll`, `fetch-artifacts`, `train`) configured via `MODAL_CONTROL_URL` and `MODAL_CONTROL_TOKEN` in `.env`.

### 5. Interactive Browser Player (`modal_app/play_diamond.py` + `play_ui.html`)
- Runs on **1× NVIDIA L4** on Modal with real-time WebSocket JPEG streaming (`16.67 FPS` target) and automatic checkpoint hot-reloading every 60s.
- **Controls:**
  - Drive: `W` `A` `S` `D` or Arrow keys (on-screen interactive key indicators).
  - Live physics sliders: **Gravity** (`0.4×–2.0×`) and **Speed** (`0.6×–1.5×`) with `1.0×` reset button.
  - Model switcher: Toggle live between **DIAMOND (Diffusion)** and **GRU** checkpoints.
  - Utilities: `R` restart from a held-out A01-Race spawn, `P` pause, `V` crisp pixel-art vs. smooth view, `F` fullscreen.

---

## Repository Structure

```text
├── command.bat                          # Quick local collection command shortcut
├── configs/
│   ├── collect_default.yaml             # TMNF collector settings, physics ranges & policy mix
│   ├── diamond_trackmania.yaml          # DIAMOND env config (num_actions: 6, 150x280)
│   ├── agent_trackmania_proto.yaml      # ~160M-param 1-track prototype UNet + 5x upsampler
│   └── agent_trackmania_full.yaml       # ~381M-param CS:GO-scale UNet + 5x upsampler
├── modal_app/
│   ├── train_diamond.py                 # Modal DDP trainer, OneDrive sync, remote dataset build, eval-curve, TensorBoard & control_api
│   ├── train_gru.py                     # Modal L4 trainer for the GRU world model baseline
│   ├── play_diamond.py                  # Modal L4 FastAPI/WebSocket server for live browser play (DIAMOND + GRU)
│   └── play_ui.html                     # Dark-theme browser driving UI with live physics sliders & model switcher
├── scripts/
│   ├── setup_tmnf_windows.ps1           # 1-time TMNF + 2.11.26 patch + TMInterface plugins bootstrap
│   ├── run_all_local.ps1                # Hands-free TMNF launch -> collect -> Modal train runner
│   ├── collect_parallel.ps1             # Spawns N parallel TMNF collector workers
│   ├── setup_onedrive_rclone.ps1        # One-time rclone OAuth -> Modal Secret for cloud-to-cloud sync
│   ├── train_on_modal.ps1               # Windows Modal launcher (OneDrive or local upload -> build -> train)
│   ├── train_on_modal.sh                # Linux/macOS Modal launcher
│   ├── call_modal_api.py                # Stdlib HTTPS client for Modal control_api (status, eval-curve, train, fetch)
│   └── plot_loss.py                     # Downloads metrics.jsonl / eval JSONL and renders loss curves
├── src/
│   ├── actions.py                       # 6-dim physics-conditioned action space + 12 discrete presets
│   ├── policies.py                      # CleanReplay, NoisyReplay, StickyExplorer, CrashAndReverse
│   ├── fetch_replays.py                 # TMNF-Exchange downloader & .Replay.gbx -> TMInterface .txt extractor
│   ├── telemetry.py                     # 20-dim TMInterface physics/state telemetry helpers
│   ├── tmi_collector.py                 # TMNF + TMInterface RGB + action + telemetry HDF5 collector (60s auto-reconnect)
│   ├── build_diamond_dataset.py         # Converts raw HDF5 -> DIAMOND full_res (zero-copy symlinks) + low_res
│   ├── verify_dataset.py                # Sanity checks shapes, action balance, and contact sheet
│   ├── gru_world_model.py               # Action-conditioned CNN + GRU world model architecture
│   └── diamond_patch/
│       ├── local_logger.py              # W&B shim -> TensorBoard + JSONL + PNG logger
│       ├── sitecustomize.py             # Auto-activates local_logger across DDP worker processes
│       └── trackmania_keymap.py         # WASD / Arrow + live physics keymap for local DIAMOND play
├── tmi_plugins/
│   ├── Physics_Mod.as                   # TMInterface AngelScript plugin for per-tick gravity/speed scaling
│   └── Python_Link.as                   # Bundled patched TMInterface 2 socket bridge for Python
├── tests/
│   └── test_pipeline.py                 # End-to-end synthetic pipeline verification
├── demo_rollout_a01_proto.png           # 24-step autoregressive rollout contact sheet (a01_proto)
├── demo_rollout_a01_proto.mp4           # 24-step autoregressive rollout video (a01_proto)
├── eval_curve_a01_proto.jsonl           # Validation loss records across checkpoints (epochs 5-43)
└── loss_curve_a01_proto.png             # Rendered denoiser & upsampler validation loss curve
```

---

## Detailed Workflows

### 1. Local Environment & Synthetic Smoke Test (No Trackmania Required)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Fast synthetic pipeline test (mock collector -> DIAMOND formatter -> verifier)
python -m src.tmi_collector --backend mock --output-dir data/mock_raw --num-episodes 4 --episode-length 50
python -m src.build_diamond_dataset --input-dir data/mock_raw --out-dir data/mock_diamond
python -m src.verify_dataset --dataset-dir data/mock_diamond --contact-sheet data/mock_contact_sheet.png
pytest
```

### 2. Real TMNF Data Collection on Windows

> **Why data collection runs on Windows (or a real Linux VM) instead of Modal:**  
> Modal containers run on **gVisor (`4.19.0-gvisor`)**, which does not support 32-bit x86 `set_thread_area` (`ENOSYS`), `modify_ldt` (`EPERM`), or ia32 `int 0x80` syscalls. Because `TmForever.exe` and `TMInterface` are 32-bit Windows binaries, Wine (both WoW64 and `qemu-i386` + `wine32`) cannot execute them inside Modal containers. Collect gameplay natively on Windows (fastest, \$0 cloud cost), then sync to Modal for dataset building and GPU training (pure 64-bit PyTorch).

1. Run `.\scripts\setup_tmnf_windows.ps1` (installs TMNF, 2.11.26 patch, `tmi_plugins/Physics_Mod.as`, and `tmi_plugins/Python_Link.as` into your true Windows Documents folder — OneDrive-safe).
2. Fetch real replays: `python -m src.fetch_replays --tmx-track-id 2233 --count 200 --out-dir tools/replays_txt`.
3. Launch collection:
   ```powershell
   .\scripts\run_all_local.ps1 -Workers 4 -TotalEpisodes 1800 -SkipTrain
   # Or if TMNF instances are already open on ports 8477..8480:
   .\scripts\collect_parallel.ps1 -Workers 4 -TotalEpisodes 1800
   ```

### 3. Training, Monitoring & Evaluation on Modal

```powershell
# Check dataset counts, checkpoints, and latest metrics
modal run modal_app/train_diamond.py --mode status --run-name a01_proto

# Open live TensorBoard in your browser
modal serve modal_app/train_diamond.py

# Evaluate all saved checkpoints + generate 24-step autoregressive rollout PNG/MP4 & loss plot
modal run modal_app/train_diamond.py --mode eval-curve --run-name a01_proto --preset proto

# Plot metrics locally from Modal volume or an eval JSONL
python scripts/plot_loss.py --run-name a01_proto --out loss_curve_a01_proto.png

# Train the GRU baseline on Modal L4 (for side-by-side comparison in the browser UI)
modal run --detach modal_app/train_gru.py --run-name a01_gru --epochs 50

# Download trained DIAMOND weights
modal volume get trackmania-diamond-vol /runs/a01_proto/checkpoints/agent.pt .\agent.pt
```

- **Auto-resume:** Modal's max container timeout is 24 hours. `modal_app/train_diamond.py` commits checkpoints to `trackmania-diamond-vol` periodically and on exit; re-running with the same `--run-name` automatically resumes from `checkpoints/state.pt`.
- **HTTPS Control API:** Once deployed (`modal deploy modal_app/train_diamond.py`), you can trigger status checks, eval curves, artifact downloads, or training runs from any machine without the Modal CLI using `scripts/call_modal_api.py`:
  ```bash
  python scripts/call_modal_api.py status --run-name a01_proto
  python scripts/call_modal_api.py eval-curve --run-name a01_proto --out-dir .
  python scripts/call_modal_api.py fetch-artifacts --run-name a01_proto --out-dir .
  ```

### 4. Local Play on Your Own GPU (e.g. RTX 5070)
```bash
git clone https://github.com/eloialonso/diamond.git
cd diamond
git checkout csgo
```
1. Copy `configs/diamond_trackmania.yaml` → `<diamond>/config/env/trackmania.yaml`.
2. Wire `src/diamond_patch/trackmania_keymap.py` into DIAMOND's interactive play loop (WASD / Arrows + `[` / `]` gravity, `-` / `=` speed, `0` reset).
3. Load your downloaded `agent.pt` and run `python src/play.py --compile` (~10–15+ FPS on an RTX 5070).
