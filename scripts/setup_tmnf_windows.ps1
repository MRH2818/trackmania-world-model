<#
.SYNOPSIS
    1-time Windows bootstrap for Trackmania Nations Forever (TMNF) + TMInterface plugins.
    Automates downloading TMNF, the 2.11.26 patch, Linesight's Python_Link.as, and Physics_Mod.as.

.EXAMPLE
    .\scripts\setup_tmnf_windows.ps1
#>
param(
    [switch]$SkipGameInstall,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$InstallersDir = Join-Path $RepoRoot "tools\installers"
$TMLoaderDir = Join-Path $RepoRoot "tools\tmloader"
$PluginsDir = Join-Path ([Environment]::GetFolderPath("MyDocuments")) "TMInterface\Plugins"

$TmnfUrl = "https://nadeo-download.cdn.ubi.com/trackmaniaforever/tmnationsforever_setup.exe"
$PatchUrl = "http://files2.trackmaniaforever.com/TmUnitedForever_Update_2010-03-15_Setup.exe"
$PythonLinkUrl = "https://raw.githubusercontent.com/Linesight-RL/linesight/main/trackmania_rl/tmi_interaction/Python_Link.as"
$TMLoaderPage = "https://donadigo.com/tminterface/installation"

New-Item -ItemType Directory -Force -Path $InstallersDir, $TMLoaderDir, $PluginsDir | Out-Null

Write-Host "=== 1-Time Windows TMNF + TMInterface Setup ===" -ForegroundColor Cyan

# 1. Install TMInterface plugins (Physics_Mod.as + Linesight Python_Link.as)
Write-Host "[1/4] Syncing TMInterface plugins -> $PluginsDir ..." -ForegroundColor Cyan
Copy-Item -Path (Join-Path $RepoRoot "tmi_plugins\Physics_Mod.as") -Destination (Join-Path $PluginsDir "Physics_Mod.as") -Force
$PythonLinkDst = Join-Path $PluginsDir "Python_Link.as"
if (-not (Test-Path $PythonLinkDst)) {
    Write-Host "      Downloading Linesight Python_Link.as..." -ForegroundColor DarkGray
    Invoke-WebRequest -Uri $PythonLinkUrl -OutFile $PythonLinkDst -UseBasicParsing
}
Write-Host "      Plugins ready: Physics_Mod.as, Python_Link.as" -ForegroundColor Green

# 2. Check / install TMNF + 2.11.26 patch
$TmnfCandidates = @(
    "${env:ProgramFiles(x86)}\TmNationsForever\TmForever.exe",
    "${env:ProgramFiles}\TmNationsForever\TmForever.exe",
    "${env:ProgramFiles(x86)}\Steam\steamapps\common\TrackMania Nations Forever\TmForever.exe"
)
$TmForeverExe = $TmnfCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if ($TmForeverExe) {
    Write-Host "[2/4] Found existing TMNF: $TmForeverExe" -ForegroundColor Green
} elseif ($SkipGameInstall) {
    Write-Host "[2/4] Skipping TMNF installer (-SkipGameInstall)." -ForegroundColor Yellow
} else {
    $TmnfSetup = Join-Path $InstallersDir "tmnationsforever_setup.exe"
    $PatchSetup = Join-Path $InstallersDir "TmUnitedForever_Update_2010-03-15_Setup.exe"

    if (-not (Test-Path $TmnfSetup)) {
        Write-Host "[2/4] Downloading TMNF installer (~500 MB)..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri $TmnfUrl -OutFile $TmnfSetup -UseBasicParsing
    }
    if (-not (Test-Path $PatchSetup)) {
        Write-Host "      Downloading TMNF 2.11.26 update patch..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri $PatchUrl -OutFile $PatchSetup -UseBasicParsing
    }

    Write-Host "      Launching TMNF installer (click Next -> Install; do NOT launch at the end)..." -ForegroundColor Yellow
    Start-Process -FilePath $TmnfSetup -Wait

    Write-Host "      Launching TMNF 2.11.26 update patch (required by TMInterface)..." -ForegroundColor Yellow
    Start-Process -FilePath $PatchSetup -Wait
}

# 3. Locate TMLoader.exe
$LoaderSearchRoots = @(
    $TMLoaderDir,
    (Join-Path $env:LOCALAPPDATA "TMLoader"),
    (Join-Path $env:USERPROFILE "Downloads"),
    (Join-Path $env:USERPROFILE "Desktop"),
    "C:\TMLoader"
) | Where-Object { Test-Path $_ }

$TMLoaderExe = $null
foreach ($root in $LoaderSearchRoots) {
    $hit = Get-ChildItem -Path $root -Filter "TMLoader.exe" -Recurse -Depth 3 -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($hit) { $TMLoaderExe = $hit.FullName; break }
}

if ($TMLoaderExe) {
    Write-Host "[3/4] Found TMLoader.exe: $TMLoaderExe" -ForegroundColor Green
} else {
    Write-Host "[3/4] TMLoader.exe not found yet." -ForegroundColor Yellow
    Write-Host "      Download TMLoader from: $TMLoaderPage" -ForegroundColor Yellow
    Write-Host "      Extract it into: $TMLoaderDir" -ForegroundColor Yellow
    if (-not $NoBrowser) {
        Start-Process $TMLoaderPage
    }
}

# 4. Print the short remaining 1-time checklist
Write-Host ""
Write-Host "[4/4] Quick 1-time checklist (takes ~1 minute):" -ForegroundColor Cyan
Write-Host "  1. Open TMLoader.exe -> point it to TmForever.exe -> install & enable 'TMInterface' on 'default'."
Write-Host "  2. Click Play once -> in Launcher Configure -> Display, disable Fullscreen (Windowed 640x480)."
Write-Host "  3. Launch TMNF, create any OFFLINE profile, then close TMNF & TMLoader."
Write-Host ""
Write-Host "Then run the entire pipeline hands-free with ONE command:" -ForegroundColor Green
Write-Host "  .\scripts\run_all_local.ps1" -ForegroundColor White
