<#
.SYNOPSIS
    One-command pipeline: upload Trackmania dataset to Modal -> verify -> launch 4x H100 training.

.EXAMPLE
    .\scripts\train_on_modal.ps1 -RunName a01_proto -Preset proto -Epochs 300
    .\scripts\train_on_modal.ps1 -RawDir data\raw_hdf5 -RemoteBuild
#>
param(
    [string]$RunName = "trackmania_proto",
    [string]$DatasetName = "diamond_trackmania",
    [string]$DatasetDir = "data\diamond_trackmania",
    [string]$RawDir = "data\raw_hdf5",
    [ValidateSet("proto", "full")]
    [string]$Preset = "proto",
    [int]$Epochs = 300,
    [string]$VolumeName = "trackmania-diamond-vol",
    [switch]$RemoteBuild,
    [switch]$SkipUpload,
    [string]$WandbProject = ""
)

$ErrorActionPreference = "Stop"

Write-Host "=== Trackmania DIAMOND -> Modal 4x H100 Launcher ===" -ForegroundColor Cyan

# 1. Ensure modal CLI is installed
if (-not (Get-Command modal -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Installing modal..." -ForegroundColor Yellow
    pip install -q "modal>=0.73.0"
}

# 2. Ensure Modal is authenticated
$tokenCheck = modal token info 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[2/5] Modal not authenticated yet. Opening browser login..." -ForegroundColor Yellow
    modal setup
} else {
    Write-Host "[2/5] Modal authenticated." -ForegroundColor Green
}

# 3. Create persistent volume (idempotent)
Write-Host "[3/5] Ensuring Modal volume '$VolumeName' exists..." -ForegroundColor Cyan
modal volume create $VolumeName 2>$null | Out-Null

# 4. Upload dataset (and optionally build low_res remotely on Modal CPU)
if (-not $SkipUpload) {
    if ($RemoteBuild) {
        if (-not (Test-Path $RawDir)) {
            throw "Raw HDF5 directory '$RawDir' not found. Collect data first with .\scripts\collect_parallel.ps1"
        }
        Write-Host "[4/5] Uploading raw HDF5s ($RawDir) -> /$VolumeName/data/raw_hdf5 ..." -ForegroundColor Cyan
        modal volume put $VolumeName $RawDir /data/raw_hdf5 --force
        Write-Host "[4/5] Building DIAMOND low_res dataset remotely on Modal CPU..." -ForegroundColor Cyan
        modal run modal_app/train_diamond.py --mode build-dataset --raw-dir raw_hdf5 --dataset-name $DatasetName
    } else {
        if (-not (Test-Path "$DatasetDir\low_res\train\info.pt")) {
            if (Test-Path $RawDir) {
                Write-Host "[4/5] '$DatasetDir' not formatted yet; formatting from '$RawDir'..." -ForegroundColor Yellow
                python -m src.build_diamond_dataset --input-dir $RawDir --out-dir $DatasetDir --link-mode hardlink
            } else {
                throw "Neither '$DatasetDir' nor '$RawDir' found. Run .\scripts\collect_parallel.ps1 first (or pass -SkipUpload if already on Modal)."
            }
        }
        Write-Host "[4/5] Uploading formatted dataset ($DatasetDir) -> /data/$DatasetName ..." -ForegroundColor Cyan
        modal volume put $VolumeName $DatasetDir "/data/$DatasetName" --force
    }
} else {
    Write-Host "[4/5] Skipping upload (-SkipUpload set)." -ForegroundColor DarkGray
}

# 5. Launch 4x H100 training detached
Write-Host "[5/5] Launching 4x H100 training (--detach) for run '$RunName' ($Preset, $Epochs epochs)..." -ForegroundColor Green
$argsList = @(
    "run", "--detach", "modal_app/train_diamond.py",
    "--run-name", $RunName,
    "--dataset-name", $DatasetName,
    "--preset", $Preset,
    "--epochs", "$Epochs"
)
if ($WandbProject -ne "") {
    $argsList += @("--wandb-project", $WandbProject)
}

& modal @argsList

Write-Host ""
Write-Host "Training launched on Modal 4x H100! You can safely close this terminal." -ForegroundColor Green
Write-Host "Check progress:      modal run modal_app/train_diamond.py --mode status --run-name $RunName"
Write-Host "Download checkpoint: modal volume get $VolumeName /runs/$RunName/checkpoints/agent.pt .\agent.pt"
