<#
.SYNOPSIS
    Hands-free end-to-end runner:
      1. Syncs TMInterface plugins (Physics_Mod.as + Python_Link.as)
      2. Launches N parallel TMNF instances via TMLoader.exe on ports BasePort..BasePort+N-1
      3. Auto-loads the target track over TMInterface and collects all episodes (resume-safe)
      4. Cleanly closes TMNF instances
      5. Uploads raw HDF5s to Modal, builds the DIAMOND dataset remotely, and launches 4x H100 training

.EXAMPLE
    # Default: 4 workers, 1,800 episodes (~30h) on A01-Race -> Modal 4x H100 proto training (300 epochs)
    .\scripts\run_all_local.ps1

    # Fast smoke run (2 workers, 10 episodes, skip Modal training):
    .\scripts\run_all_local.ps1 -Workers 2 -TotalEpisodes 10 -SkipTrain
#>
param(
    [int]$Workers = 4,
    [int]$TotalEpisodes = 1800,
    [string]$Track = "A01-Race",
    [int]$BasePort = 8477,
    [string]$Config = "configs\collect_default.yaml",
    [string]$OutputDir = "data\raw_hdf5",
    [string]$TMLoaderPath = "",
    [string]$TMLoaderProfile = "default",
    [int]$ConnectTimeout = 120,
    [string]$RunName = "a01_proto",
    [string]$DatasetName = "diamond_trackmania",
    [ValidateSet("proto", "full")]
    [string]$Preset = "proto",
    [int]$Epochs = 300,
    [string]$WandbProject = "",
    [switch]$SkipCollect,
    [switch]$SkipTrain,
    [switch]$KeepGameOpen,
    [switch]$ManualMap
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

try {
    Write-Host "=== Trackmania World Model: Hands-Free Local Collect -> Modal 4x H100 ===" -ForegroundColor Cyan

    if (-not $SkipCollect) {
        # 0. Pick a Python interpreter that has cv2, h5py, yaml, numpy (handles conda / multiple Pythons / .venv)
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
                if ($LASTEXITCODE -eq 0) {
                    $PythonExe = $cand
                    break
                }
            }
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if (-not $PythonExe) {
            $PythonExe = ($PythonCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1)
            if (-not $PythonExe) { throw "No python executable found on PATH." }
            Write-Host "[0/4] Installing missing collector dependencies into $PythonExe ..." -ForegroundColor Yellow
            & $PythonExe -m pip install -q -r (Join-Path $RepoRoot "requirements.txt")
        }
        Write-Host "[1/4] Using Python: $PythonExe" -ForegroundColor Green

        # 1. Ensure TMInterface plugins are synced to the true Windows Documents folder (handles OneDrive!)
        $DocsDir = [Environment]::GetFolderPath("MyDocuments")
        $PluginsDir = Join-Path $DocsDir "TMInterface\Plugins"
        New-Item -ItemType Directory -Force -Path $PluginsDir | Out-Null
        Copy-Item -Path (Join-Path $RepoRoot "tmi_plugins\Physics_Mod.as") -Destination (Join-Path $PluginsDir "Physics_Mod.as") -Force
        Copy-Item -Path (Join-Path $RepoRoot "tmi_plugins\Python_Link.as") -Destination (Join-Path $PluginsDir "Python_Link.as") -Force
        Write-Host "[1/4] Plugins synced -> $PluginsDir" -ForegroundColor Green

        # Ensure extracted .txt replays exist in tools\replays_txt (auto-extract from tools\replays_gbx if needed)
        $ReplaysTxtDir = Join-Path $RepoRoot "tools\replays_txt"
        $ReplaysGbxDir = Join-Path $RepoRoot "tools\replays_gbx"
        $ExistingTxt = @(Get-ChildItem -Path $ReplaysTxtDir -Filter "*.txt" -ErrorAction SilentlyContinue).Count
        if ($ExistingTxt -eq 0 -and (Test-Path $ReplaysGbxDir)) {
            $CachedGbx = @(Get-ChildItem -Path $ReplaysGbxDir -Filter "*.gbx" -ErrorAction SilentlyContinue).Count
            if ($CachedGbx -gt 0) {
                Write-Host "[1/4] Extracting $CachedGbx cached .Replay.gbx files -> tools\replays_txt ..." -ForegroundColor Yellow
                & $PythonExe -m src.fetch_replays --count 0 --cache-dir $ReplaysGbxDir --out-dir $ReplaysTxtDir
            }
        }

        # Ensure the target track .Challenge.Gbx is in My Challenges so TMInterface `map <name>` always finds it
        $TrackGbx = if ($Track.ToLower().EndsWith(".gbx")) { $Track } else { "$Track.Challenge.Gbx" }
        $MyChallengesDir = Join-Path $DocsDir "TmForever\Tracks\Challenges\My Challenges"
        $TrackDst = Join-Path $MyChallengesDir $TrackGbx
        if (-not (Test-Path $TrackDst)) {
            $GameTrackRoots = @(
                "${env:ProgramFiles(x86)}\TmNationsForever\GameData\Tracks",
                "${env:ProgramFiles}\TmNationsForever\GameData\Tracks",
                "${env:ProgramFiles(x86)}\Steam\steamapps\common\TrackMania Nations Forever\GameData\Tracks"
            ) | Where-Object { Test-Path $_ }
            foreach ($groot in $GameTrackRoots) {
                $foundTrack = Get-ChildItem -Path $groot -Filter $TrackGbx -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($foundTrack) {
                    New-Item -ItemType Directory -Force -Path $MyChallengesDir | Out-Null
                    Copy-Item -Path $foundTrack.FullName -Destination $TrackDst -Force
                    Write-Host "[1/4] Copied $TrackGbx -> $MyChallengesDir" -ForegroundColor Green
                    break
                }
            }
        }

        # 2. Locate TMLoader.exe
        if ($TMLoaderPath -eq "") {
            $SearchRoots = @(
                (Join-Path $RepoRoot "tools\tmloader"),
                (Join-Path $env:LOCALAPPDATA "TMLoader"),
                (Join-Path $env:USERPROFILE "Downloads"),
                (Join-Path $env:USERPROFILE "Desktop"),
                "C:\TMLoader"
            ) | Where-Object { Test-Path $_ }

            foreach ($root in $SearchRoots) {
                $hit = Get-ChildItem -Path $root -Filter "TMLoader.exe" -Recurse -Depth 3 -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($hit) { $TMLoaderPath = $hit.FullName; break }
            }
        }
        if ($TMLoaderPath -eq "" -or -not (Test-Path $TMLoaderPath)) {
            throw "TMLoader.exe not found. Run .\scripts\setup_tmnf_windows.ps1 first, or pass -TMLoaderPath 'C:\path\to\TMLoader.exe'."
        }
        Write-Host "[1/4] Using TMLoader: $TMLoaderPath" -ForegroundColor Green

        # Snapshot existing TmForever PIDs so we only clean up instances we spawned
        $ExistingGamePids = @(Get-Process -Name "TmForever" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
        $LoaderProcs = @()
        $CollectorProcs = @()

        try {
            # 3. Spawn N TMNF instances via TMLoader on disjoint ports
            Write-Host "[2/4] Launching $Workers TMNF instances on ports $BasePort..$($BasePort + $Workers - 1)..." -ForegroundColor Cyan
            $LoaderDir = Split-Path -Parent $TMLoaderPath
            for ($w = 0; $w -lt $Workers; $w++) {
                $port = $BasePort + $w
                $LoaderProcs += Start-Process -FilePath $TMLoaderPath -WorkingDirectory $LoaderDir -ArgumentList @(
                    "run", "TmForever", $TMLoaderProfile, "`"/configstring=set custom_port $port; set skip_map_load_screens true`""
                ) -PassThru
                Start-Sleep -Seconds 3
            }

            # 4. Spawn N parallel Python collector workers with --auto-load-map
            $perWorker = [int][Math]::Ceiling($TotalEpisodes / $Workers)
            Write-Host "[3/4] Starting $Workers collector workers ($TotalEpisodes episodes on '$Track' -> $OutputDir)..." -ForegroundColor Cyan
            for ($w = 0; $w -lt $Workers; $w++) {
                $port = $BasePort + $w
                $startEp = $w * $perWorker
                $count = [Math]::Min($perWorker, $TotalEpisodes - $startEp)
                if ($count -le 0) { break }

                Write-Host "      Worker $w -> port $port, episodes $startEp..$($startEp + $count - 1)" -ForegroundColor DarkGray
                $WorkerArgs = @(
                    "-m", "src.tmi_collector",
                    "--config", $Config,
                    "--track", $Track,
                    "--output-dir", $OutputDir,
                    "--worker-id", "$w",
                    "--num-workers", "$Workers",
                    "--tmi-port", "$port",
                    "--start-episode", "$startEp",
                    "--num-episodes", "$count",
                    "--replays-first",
                    "--connect-timeout", "$ConnectTimeout"
                )
                if (-not $ManualMap) {
                    $WorkerArgs += "--auto-load-map"
                }
                $CollectorProcs += Start-Process -FilePath $PythonExe -NoNewWindow -PassThru -ArgumentList $WorkerArgs
            }

            if ($ManualMap) {
                Write-Host "      Navigate to '$Track' in each TMNF window — workers will take over automatically!" -ForegroundColor Yellow
            }
            Write-Host "      Collecting hands-free... (press Ctrl+C to stop safely; re-running auto-resumes)" -ForegroundColor Green
            $CollectorProcs | Wait-Process

            $Failed = $CollectorProcs | Where-Object { $_.ExitCode -ne 0 }
            if ($Failed) {
                throw "One or more collector workers exited with a non-zero exit code."
            }
        } finally {
            if (-not $KeepGameOpen) {
                Write-Host "      Closing spawned TMNF instances..." -ForegroundColor DarkGray
                Get-Process -Name "TmForever" -ErrorAction SilentlyContinue |
                    Where-Object { $ExistingGamePids -notcontains $_.Id } |
                    Stop-Process -Force -ErrorAction SilentlyContinue
                foreach ($p in $LoaderProcs) {
                    if ($p -and -not $p.HasExited) {
                        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                    }
                }
            }
        }

        $CollectedCount = @(Get-ChildItem -Path $OutputDir -Filter "*.hdf5" -Recurse -ErrorAction SilentlyContinue).Count
        Write-Host "[3/4] Collection complete! Found $CollectedCount HDF5 episodes in '$OutputDir'." -ForegroundColor Green
    } else {
        Write-Host "[1-3/4] Skipping collection (-SkipCollect)." -ForegroundColor DarkGray
    }

    if (-not $SkipTrain) {
        Write-Host "[4/4] Uploading to Modal, building DIAMOND dataset, and launching 4x H100 training..." -ForegroundColor Cyan
        $TrainScript = Join-Path $PSScriptRoot "train_on_modal.ps1"
        $TrainArgs = @{
            RunName     = $RunName
            DatasetName = $DatasetName
            RawDir      = $OutputDir
            Preset      = $Preset
            Epochs      = $Epochs
            RemoteBuild = $true
        }
        if ($WandbProject -ne "") {
            $TrainArgs["WandbProject"] = $WandbProject
        }
        & $TrainScript @TrainArgs
    } else {
        Write-Host "[4/4] Skipping Modal training (-SkipTrain)." -ForegroundColor DarkGray
    }
} finally {
    Pop-Location
}
