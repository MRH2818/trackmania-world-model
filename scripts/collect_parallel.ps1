<#
.SYNOPSIS
    Spawns N parallel TMNF + TMInterface collector workers with disjoint episode ranges and ports.

.EXAMPLE
    # Collect ~30 hours (1,800 episodes x 1000 steps @ 16.67 Hz) across 4 TMNF instances:
    .\scripts\collect_parallel.ps1 -Workers 4 -TotalEpisodes 1800
#>
param(
    [int]$Workers = 4,
    [int]$TotalEpisodes = 1800,
    [int]$BasePort = 8477,
    [string]$Config = "configs\collect_default.yaml",
    [string]$OutputDir = "data\raw_hdf5"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonCandidates = @()
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPy) { $PythonCandidates += $VenvPy }
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $WherePy = @(where.exe python 2>$null)
    if ($WherePy) { $PythonCandidates += $WherePy }
    $PyLauncherExe = (& py -3 -c "import sys; print(sys.executable)" 2>$null)
    if ($PyLauncherExe) { $PythonCandidates += $PyLauncherExe }
    $PythonExe = $null
    foreach ($cand in ($PythonCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique)) {
        & $cand -c "import cv2, h5py, yaml, numpy" 1>$null 2>$null
        if ($LASTEXITCODE -eq 0) { $PythonExe = $cand; break }
    }
} finally {
    $ErrorActionPreference = $prevEap
}
if (-not $PythonExe) { $PythonExe = "python" }

$perWorker = [Math]::Ceiling($TotalEpisodes / $Workers)
Write-Host "Launching $Workers parallel TMNF collector workers ($perWorker episodes each = ~$TotalEpisodes total) using $PythonExe..." -ForegroundColor Cyan
Write-Host "Make sure $Workers TMNF instances are running with TMInterface on ports $BasePort..$($BasePort + $Workers - 1)." -ForegroundColor Yellow

$jobs = @()
for ($w = 0; $w -lt $Workers; $w++) {
    $port = $BasePort + $w
    $startEp = $w * $perWorker
    $count = [Math]::Min($perWorker, $TotalEpisodes - $startEp)
    if ($count -le 0) { break }

    Write-Host "  Worker $w -> port $port, episodes $startEp..$($startEp + $count - 1)"
    $jobs += Start-Process -FilePath $PythonExe -ArgumentList @(
        "-m", "src.tmi_collector",
        "--config", $Config,
        "--output-dir", $OutputDir,
        "--worker-id", "$w",
        "--tmi-port", "$port",
        "--start-episode", "$startEp",
        "--num-episodes", "$count"
    ) -PassThru
}

Write-Host "All $Workers workers started. Waiting for completion..." -ForegroundColor Green
$jobs | Wait-Process
Write-Host "Collection complete! Next step: .\scripts\train_on_modal.ps1 -RemoteBuild" -ForegroundColor Green
