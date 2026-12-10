<#
.SYNOPSIS
    One-time setup for direct Cloud-to-Cloud OneDrive -> Modal transfer (0 GB local disk used).

.DESCRIPTION
    1. Installs rclone via winget if missing.
    2. Opens your browser for a one-time Microsoft OneDrive OAuth login (`rclone config create onedrive onedrive`).
    3. Verifies rclone can see your HDF5 files in OneDrive.
    4. Stores your rclone.conf securely as a Modal Secret (`onedrive-rclone-secret`).

.EXAMPLE
    .\scripts\setup_onedrive_rclone.ps1
#>
param(
    [string]$RemoteName = "onedrive",
    [string]$OneDriveSubpath = "trackmania_world_model/data/raw_hdf5",
    [string]$SecretName = "onedrive-rclone-secret"
)

$ErrorActionPreference = "Stop"

Write-Host "=== OneDrive -> Modal Cloud-to-Cloud Setup (rclone) ===" -ForegroundColor Cyan

# 1. Ensure rclone is installed
$rcloneCmd = Get-Command rclone -ErrorAction SilentlyContinue
if (-not $rcloneCmd) {
    Write-Host "[1/4] Installing rclone via winget..." -ForegroundColor Yellow
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    winget install --id Rclone.Rclone -e --silent --accept-package-agreements --accept-source-agreements
    $ErrorActionPreference = $prev
    # Refresh PATH in current session
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    $rcloneCmd = Get-Command rclone -ErrorAction SilentlyContinue
    if (-not $rcloneCmd) {
        throw "rclone was installed but is not on PATH yet. Open a new PowerShell window and re-run .\scripts\setup_onedrive_rclone.ps1"
    }
}
Write-Host "[1/4] Found rclone: $($rcloneCmd.Source)" -ForegroundColor Green

# 2. Authenticate Microsoft OneDrive via interactive rclone config (lets you pick the right drive)
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& rclone lsd "${RemoteName}:" 2>$null | Out-Null
$alreadyWorks = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $prev

if ($alreadyWorks) {
    Write-Host "[2/4] Existing rclone remote '$RemoteName' is already working." -ForegroundColor Green
} else {
    Write-Host "[2/4] Launching interactive 'rclone config'..." -ForegroundColor Cyan
    Write-Host "      Follow these quick prompts:" -ForegroundColor Yellow
    Write-Host "        1) n (New remote)  -> name: $RemoteName" -ForegroundColor White
    Write-Host "        2) Storage: onedrive" -ForegroundColor White
    Write-Host "        3) client_id / client_secret / region / tenant: press Enter (leave blank)" -ForegroundColor White
    Write-Host "        4) Edit advanced config? n  |  Use web browser to auto-authenticate? y" -ForegroundColor White
    Write-Host "        5) Type of connection: 1 (OneDrive Personal or Business)" -ForegroundColor White
    Write-Host "        6) Pick your Personal OneDrive drive (avoid SharePoint 'b!...' drives if multiple appear)" -ForegroundColor White
    Write-Host "        7) Confirm y -> q (Quit config)" -ForegroundColor White
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & rclone config
    $cfgExit = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($cfgExit -ne 0) {
        throw "rclone config exited with code $cfgExit"
    }
}

# 3. Verify remote path visibility (strictly read-only list)
$fullRemote = "${RemoteName}:${OneDriveSubpath}"
Write-Host "[3/4] Checking OneDrive folder '$fullRemote'..." -ForegroundColor Cyan
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$sample = & rclone lsf $fullRemote --files-only -R --include "*.hdf5" 2>&1
$lsExit = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($lsExit -eq 0 -and $sample) {
    $count = ($sample | Measure-Object).Count
    Write-Host "[3/4] Verified! Found $count .hdf5 files in '$fullRemote'." -ForegroundColor Green
} else {
    Write-Host "[3/4] Could not find '$fullRemote'. Listing top-level OneDrive folders so you can check the exact path:" -ForegroundColor Yellow
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & rclone lsd "${RemoteName}:"
    $ErrorActionPreference = $prev
    Write-Host "      You can pass -OneDrivePath `"${RemoteName}:<your_path>`" to train_on_modal.ps1 later." -ForegroundColor Yellow
}

# 4. Upload rclone.conf securely as a Modal Secret
$confPathLine = (& rclone config file | Select-Object -Last 1).Trim()
if (-not (Test-Path $confPathLine)) {
    throw "Could not locate rclone.conf at '$confPathLine'"
}
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($confPathLine))

Write-Host "[4/4] Saving rclone.conf to Modal Secret '$SecretName'..." -ForegroundColor Cyan
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& modal secret create $SecretName "RCLONE_CONF_B64=$b64" --force
$secExit = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($secExit -ne 0) {
    throw "Failed to create Modal secret '$SecretName' (exit code $secExit)"
}

Write-Host ""
Write-Host "Setup complete! Now run cloud-to-cloud sync + build + H100:2 training (0 GB local disk used):" -ForegroundColor Green
Write-Host "  .\scripts\train_on_modal.ps1 -FromOneDrive -RunName a01_proto -Gpu H100:2 -Epochs 300" -ForegroundColor White
