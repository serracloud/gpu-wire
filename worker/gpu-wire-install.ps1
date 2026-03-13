# GPU Wire Worker — Windows Installer
# Downloads rpc-server.exe (CUDA) and sets up the worker agent.
#
# Usage (Admin PowerShell):
#   .\gpu-wire-install.ps1 `
#     -OrchestratorUrl "http://192.168.10.22:50051" `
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

# Create install directory
if (-not (Test-Path $InstallDir)) { New-Item -ItemType Directory -Path $InstallDir | Out-Null }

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

# Find rpc-server.exe wherever it extracted
$rpcBin = Get-ChildItem -Path $InstallDir -Recurse -Filter "rpc-server.exe" | Select-Object -First 1
if (-not $rpcBin) {
    Write-Host "ERROR: rpc-server.exe not found after extraction. Check zip structure." -ForegroundColor Red
    exit 1
}
# Normalize to a known path
$binDir = "$InstallDir\bin"
if (-not (Test-Path $binDir)) { New-Item -ItemType Directory -Path $binDir | Out-Null }
Copy-Item $rpcBin.FullName "$binDir\rpc-server.exe" -Force
Write-Host "rpc-server.exe installed to $binDir\rpc-server.exe"

# Open Windows Firewall for RPC port (AI-01 connects inbound to this worker)
$fwRuleName = "GPU Wire RPC (port $RpcPort)"
$existingRule = Get-NetFirewallRule -DisplayName $fwRuleName -ErrorAction SilentlyContinue
if (-not $existingRule) {
    New-NetFirewallRule -DisplayName $fwRuleName `
        -Direction Inbound -Protocol TCP -LocalPort $RpcPort `
        -RemoteAddress 192.168.10.22 -Action Allow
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

# Install Python dependencies
& python -m pip install -q requests

# Copy worker agent
$workerSrc = Join-Path $PSScriptRoot "gpu_wire_worker.py"
if (Test-Path $workerSrc) {
    Copy-Item $workerSrc "$InstallDir\gpu_wire_worker.py"
}

# Create startup script
$startScript = @"
@echo off
cd /d $InstallDir
python gpu_wire_worker.py ^
    --orchestrator-url $OrchestratorUrl ^
    --auth-token $AuthToken ^
    --host $HostIP ^
    --rpc-port $RpcPort ^
    --rpc-server-binary "$InstallDir\bin\rpc-server.exe"
"@
[IO.File]::WriteAllText("$InstallDir\start-worker.bat", $startScript)

# Register as Windows service via NSSM (if available) or create scheduled task
$nssmPath = Get-Command nssm -ErrorAction SilentlyContinue
if ($nssmPath) {
    & nssm install "GPUWireWorker" python "$InstallDir\gpu_wire_worker.py" `
        "--orchestrator-url" $OrchestratorUrl `
        "--auth-token" $AuthToken `
        "--host" $HostIP `
        "--rpc-port" $RpcPort `
        "--rpc-server-binary" "$InstallDir\bin\rpc-server.exe"
    & nssm set "GPUWireWorker" AppDirectory $InstallDir
    & nssm start "GPUWireWorker"
    Write-Host "Installed as Windows service (GPUWireWorker) via NSSM"
} else {
    # Fallback: scheduled task that runs at logon
    $action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$InstallDir\start-worker.bat`"" -WorkingDirectory $InstallDir
    $trigger = New-ScheduledTaskTrigger -AtLogon
    Register-ScheduledTask -TaskName "GPUWireWorker" -Action $action -Trigger $trigger -RunLevel Highest -Force
    Write-Host "Registered as scheduled task (GPUWireWorker)"
    # Start immediately
    Start-Process -FilePath "cmd.exe" -ArgumentList "/c `"$InstallDir\start-worker.bat`"" -WorkingDirectory $InstallDir
    Write-Host "Worker started"
}

Write-Host ""
Write-Host "=== GPU Wire Worker installed ===" -ForegroundColor Green
Write-Host "  Install dir: $InstallDir"
Write-Host "  Manual start: $InstallDir\start-worker.bat"
