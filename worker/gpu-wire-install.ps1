# GPU Wire Worker — Windows Installer
# Downloads rpc-server.exe (CUDA) and sets up the worker agent.
#
# Usage (Admin PowerShell):
#   .\gpu-wire-install.ps1 `
#     -OrchestratorUrl "http://10.10.10.10:11434" `
#     -AuthToken "<token>" `
#     -HostIP "<this-machine-ip>"

param(
    [Parameter(Mandatory)][string]$OrchestratorUrl,
    [Parameter(Mandatory)][string]$AuthToken,
    [Parameter(Mandatory)][string]$HostIP,
    [int]$RpcPort = 50052
)

$ErrorActionPreference = "Stop"
$InstallDir = "C:\gpu-wire"
$LlamaCppVersion = "b8322"
$CudaVersion = "12.4"

Write-Host "=== GPU Wire Worker Installer ===" -ForegroundColor Cyan

# Check for NVIDIA GPU
try {
    $gpuName = & nvidia-smi --query-gpu=name --format=csv,noheader | Select-Object -First 1
    Write-Host "GPU detected: $gpuName"
} catch {
    Write-Host "ERROR: nvidia-smi not found. Install NVIDIA drivers first." -ForegroundColor Red
    exit 1
}

# Kill any running rpc-server or worker processes so DLLs aren't locked
Get-Process -Name "rpc-server" -ErrorAction SilentlyContinue | Stop-Process -Force
Get-Process -Name "python","pythonw" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep 3

# Create install directory
if (-not (Test-Path $InstallDir)) { New-Item -ItemType Directory -Path $InstallDir | Out-Null }

$binDir = "$InstallDir\bin"
$versionFile = "$InstallDir\.installed-version"
$installedVersion = if (Test-Path $versionFile) { Get-Content $versionFile -Raw | ForEach-Object { $_.Trim() } } else { "" }

if ($installedVersion -eq $LlamaCppVersion -and (Test-Path "$binDir\rpc-server.exe")) {
    Write-Host "llama.cpp $LlamaCppVersion already installed, skipping download/extract."
} else {
    # Download llama.cpp CUDA release
    $binArchive = "llama-$LlamaCppVersion-bin-win-cuda-$CudaVersion-x64.zip"
    $cudartArchive = "cudart-llama-bin-win-cuda-$CudaVersion-x64.zip"
    $baseUrl = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaCppVersion"

    foreach ($archive in @($binArchive, $cudartArchive)) {
        $dest = "$InstallDir\$archive"
        if (-not (Test-Path $dest)) {
            Write-Host "Downloading $archive..."
            Invoke-WebRequest -Uri "$baseUrl/$archive" -OutFile $dest
        }
        Expand-Archive -Path $dest -DestinationPath $InstallDir -Force
    }

    # Find rpc-server.exe wherever it extracted and normalize to a known path
    $rpcBin = Get-ChildItem -Path $InstallDir -Recurse -Filter "rpc-server.exe" |
        Where-Object { $_.FullName -notlike "*\bin\*" } | Select-Object -First 1
    if (-not $rpcBin) {
        Write-Host "ERROR: rpc-server.exe not found after extraction. Check zip structure." -ForegroundColor Red
        exit 1
    }
    if (-not (Test-Path $binDir)) { New-Item -ItemType Directory -Path $binDir | Out-Null }
    Copy-Item $rpcBin.FullName "$binDir\rpc-server.exe" -Force
    # Copy DLLs from the same source directory so Windows can find them at runtime
    Get-ChildItem -Path $rpcBin.DirectoryName -Filter "*.dll" |
        ForEach-Object { Copy-Item $_.FullName "$binDir\" -Force }
    $LlamaCppVersion | Set-Content $versionFile
    Write-Host "rpc-server.exe + DLLs installed to $binDir\"
}

# Open Windows Firewall for RPC port (AI-01 connects inbound to this worker)
$fwRuleName = "GPU Wire RPC (port $RpcPort)"
$existingRule = Get-NetFirewallRule -DisplayName $fwRuleName -ErrorAction SilentlyContinue
if (-not $existingRule) {
    New-NetFirewallRule -DisplayName $fwRuleName `
        -Direction Inbound -Protocol TCP -LocalPort $RpcPort `
        -RemoteAddress 10.10.10.10 -Action Allow
    Write-Host "Firewall rule added: allow 192.168.10.22 -> port $RpcPort"
} else {
    Write-Host "Firewall rule already exists: $fwRuleName"
}

# Check for Python
try {
    $pyVersion = & python --version 2>&1
    Write-Host "Python: $pyVersion"
} catch {
    Write-Host "ERROR: Python not found. Install Python 3.12+ first." -ForegroundColor Red
    exit 1
}

# Locate pythonw.exe (no-console launcher, same dir as python.exe)
$pythonExe = (Get-Command python).Source
$pythonwExe = Join-Path (Split-Path $pythonExe) "pythonw.exe"
if (-not (Test-Path $pythonwExe)) {
    Write-Host "WARNING: pythonw.exe not found alongside python.exe, falling back to python.exe" -ForegroundColor Yellow
    $pythonwExe = $pythonExe
}
Write-Host "Using: $pythonwExe"

# Install Python dependencies
& python -m pip install -q requests

# Copy worker agent
$workerSrc = Join-Path $PSScriptRoot "gpu_wire_worker.py"
if (Test-Path $workerSrc) {
    Copy-Item $workerSrc "$InstallDir\gpu_wire_worker.py"
}

$workerArgs = "--orchestrator-url `"$OrchestratorUrl`" --auth-token `"$AuthToken`" --host `"$HostIP`" --rpc-port $RpcPort --rpc-server-binary `"$InstallDir\bin\rpc-server.exe`""

# Remove existing service/task if reinstalling
$existingSvc = Get-Service "GPUWireWorker" -ErrorAction SilentlyContinue
if ($existingSvc) {
    Stop-Service "GPUWireWorker" -Force -ErrorAction SilentlyContinue
    & sc.exe delete "GPUWireWorker" | Out-Null
    Start-Sleep 2
}
Unregister-ScheduledTask -TaskName "GPUWireWorker" -Confirm:$false -ErrorAction SilentlyContinue

# Register as Windows service via NSSM (if available) — cleanest option
$nssmPath = Get-Command nssm -ErrorAction SilentlyContinue
if ($nssmPath) {
    & nssm install "GPUWireWorker" $pythonwExe "$InstallDir\gpu_wire_worker.py $workerArgs"
    & nssm set "GPUWireWorker" AppDirectory $InstallDir
    & nssm set "GPUWireWorker" DisplayName "GPU Wire Worker"
    & nssm set "GPUWireWorker" Start SERVICE_AUTO_START
    & nssm start "GPUWireWorker"
    Write-Host "Installed as Windows service (GPUWireWorker) via NSSM — runs silently in background"
} else {
    # Fallback: scheduled task using pythonw.exe (no console window)
    $action = New-ScheduledTaskAction `
        -Execute $pythonwExe `
        -Argument "$InstallDir\gpu_wire_worker.py $workerArgs" `
        -WorkingDirectory $InstallDir
    $triggerBoot  = New-ScheduledTaskTrigger -AtStartup
    $triggerLogon = New-ScheduledTaskTrigger -AtLogon
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
    Register-ScheduledTask -TaskName "GPUWireWorker" -Action $action `
        -Trigger @($triggerBoot, $triggerLogon) `
        -RunLevel Highest -Settings $settings -Force | Out-Null
    Write-Host "Registered as scheduled task (GPUWireWorker) — starts at boot/logon, no console window"
    # Start immediately without a visible window
    Start-Process -FilePath $pythonwExe -ArgumentList "$InstallDir\gpu_wire_worker.py $workerArgs" `
        -WorkingDirectory $InstallDir -WindowStyle Hidden
    Write-Host "Worker started in background"
}

Write-Host ""
Write-Host "=== GPU Wire Worker installed ===" -ForegroundColor Green
Write-Host "  Install dir: $InstallDir"
Write-Host "  Manual start: $InstallDir\start-worker.bat"
