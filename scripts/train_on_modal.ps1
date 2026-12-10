<#
.SYNOPSIS
    One-command pipeline: safely upload raw Trackmania HDF5s -> remote zero-copy build -> verify -> launch DIAMOND training on Modal with TensorBoard + JSONL logging.

.EXAMPLE
    .\scripts\train_on_modal.ps1 -FromOneDrive -RunName a01_proto -Gpu H100:2 -Epochs 300
    .\scripts\train_on_modal.ps1 -Gpu L40S:4 -RunName a01_proto_l40s -Epochs 300
    .\scripts\train_on_modal.ps1 -SkipUpload -SkipBuild
#>
param(
    [string]$RunName = "a01_proto",
    [string]$DatasetName = "diamond_trackmania",
    [string]$RawDir = "data\raw_hdf5",
    [switch]$FromOneDrive,
    [string]$OneDrivePath = "onedrive:trackmania_world_model/data/raw_hdf5",
    [ValidateSet("H100:2", "L40S:4", "A100-40GB:4", "H100:4", "L40S", "L4")]
    [string]$Gpu = "H100:2",
    [ValidateSet("proto", "full")]
    [string]$Preset = "proto",
    [int]$Epochs = 300,
    [string]$VolumeName = "trackmania-diamond-vol",
    [switch]$SkipUpload,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

function Invoke-Modal {
    param([Parameter(Mandatory)][string[]]$ModalArgs)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & modal @ModalArgs
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) {
        throw "modal $($ModalArgs -join ' ') failed with exit code $code"
    }
}

Write-Host "=== Trackmania DIAMOND -> Modal ($Gpu) Launcher (TensorBoard + JSONL Logging) ===" -ForegroundColor Cyan

# 1. Ensure modal CLI is installed
if (-not (Get-Command modal -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Installing modal..." -ForegroundColor Yellow
    pip install -q "modal>=0.73.0"
}

# 2. Ensure Modal is authenticated
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$tokenCheck = modal token info 2>&1
$tokenExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($tokenExit -ne 0) {
    Write-Host "[2/5] Modal not authenticated yet. Opening browser login..." -ForegroundColor Yellow
    modal setup
} else {
    Write-Host "[2/5] Modal authenticated." -ForegroundColor Green
}

# 3. Create persistent volume (idempotent — ignore 'already exists' cleanly in PS 5.1)
Write-Host "[3/5] Ensuring Modal volume '$VolumeName' exists..." -ForegroundColor Cyan
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$volOut = modal volume create $VolumeName 2>&1
$volExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($volExit -eq 0) {
    Write-Host "[3/5] Created volume '$VolumeName'." -ForegroundColor Green
} elseif ($volOut -match "already exists") {
    Write-Host "[3/5] Volume '$VolumeName' already exists." -ForegroundColor Green
} else {
    throw "Failed to create Modal volume '$VolumeName': $volOut"
}

# 4. Sync/upload raw HDF5s (keeps local & OneDrive files strictly read-only) and build remotely with symlinks
if (-not $SkipUpload) {
    if ($FromOneDrive) {
        Write-Host "[4/5] Cloud-to-cloud sync: $OneDrivePath -> /$VolumeName/data/raw_hdf5 (0 GB local disk)..." -ForegroundColor Cyan
        Invoke-Modal @("run", "modal_app/train_diamond.py", "--mode", "sync-onedrive", "--onedrive-path", $OneDrivePath, "--raw-dir", "raw_hdf5")
    } else {
        if (-not (Test-Path $RawDir)) {
            throw "Raw HDF5 directory '$RawDir' not found."
        }
        $rawCount = (Get-ChildItem -Path $RawDir -Recurse -Filter "*.hdf5").Count
        Write-Host "[4/5] Uploading $rawCount raw HDF5 episodes ($RawDir) -> /$VolumeName/data/raw_hdf5 (local files untouched)..." -ForegroundColor Cyan
        Invoke-Modal @("volume", "put", $VolumeName, $RawDir, "/data/raw_hdf5", "--force")
    }
} else {
    Write-Host "[4/5] Skipping upload (-SkipUpload set)." -ForegroundColor DarkGray
}

if (-not $SkipBuild) {
    Write-Host "[4/5] Building DIAMOND dataset remotely on Modal CPU (zero-copy symlinks)..." -ForegroundColor Cyan
    Invoke-Modal @("run", "modal_app/train_diamond.py", "--mode", "build-dataset", "--raw-dir", "raw_hdf5", "--dataset-name", $DatasetName)
    Write-Host "[4/5] Verifying formatted dataset on Modal volume before GPU launch..." -ForegroundColor Cyan
    Invoke-Modal @("run", "modal_app/train_diamond.py", "--mode", "verify", "--dataset-name", $DatasetName)
} else {
    Write-Host "[4/5] Skipping remote build/verify (-SkipBuild set)." -ForegroundColor DarkGray
}

# 5. Launch training detached
Write-Host "[5/5] Launching DIAMOND training (--detach) on $Gpu for run '$RunName' ($Preset, $Epochs epochs)..." -ForegroundColor Green
$argsList = @(
    "run", "--detach", "modal_app/train_diamond.py",
    "--mode", "train",
    "--gpu", $Gpu,
    "--run-name", $RunName,
    "--dataset-name", $DatasetName,
    "--preset", $Preset,
    "--epochs", "$Epochs"
)

Invoke-Modal $argsList

Write-Host ""
Write-Host "Training launched on Modal ($Gpu)! You can safely close this terminal." -ForegroundColor Green
Write-Host "Check CLI metrics:   modal run modal_app/train_diamond.py --mode status --run-name $RunName"
Write-Host "Live TensorBoard UI: modal serve modal_app/train_diamond.py"
Write-Host "Download metrics:    modal volume get $VolumeName /runs/$RunName/metrics.jsonl .\metrics.jsonl"
Write-Host "Download checkpoint: modal volume get $VolumeName /runs/$RunName/checkpoints/agent.pt .\agent.pt"
