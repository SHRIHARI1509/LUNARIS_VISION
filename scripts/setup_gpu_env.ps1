<#
.SYNOPSIS
Creates and validates a standalone CUDA 12.8 virtual environment (.venv-gpu) for LUNARIS-VISION
targeting Windows + NVIDIA RTX 5070 Laptop GPU (8 GB VRAM).
#>
param(
    [string]$PythonExe = "python",
    [string]$VenvPath = ".venv-gpu",
    [switch]$SkipTorchInstall
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== LUNARIS-VISION GPU Environment Setup ===" -ForegroundColor Cyan
Write-Host "Repository Root: $RepoRoot"

$PyVersion = & $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
Write-Host "Host Python Version: $PyVersion"
if (-not ($PyVersion -match "^3\.(11|12)\.")) {
    Write-Warning "Recommended Python is 3.11.x (verified baseline 3.11.9). Detected $PyVersion."
}

$VenvFull = Join-Path $RepoRoot $VenvPath
if (-not (Test-Path $VenvFull)) {
    Write-Host "Creating virtual environment at $VenvFull..."
    & $PythonExe -m venv $VenvFull
}

$VenvPython = Join-Path $VenvFull "Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip wheel setuptools

if (-not $SkipTorchInstall) {
    Write-Host "Installing PyTorch 2.11.0+cu128 + TorchVision 0.26.0+cu128 (RTX 50-series Blackwell sm_120 support)..."
    & $VenvPython -m pip install "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128
}

Write-Host "Installing LUNARIS-VISION GPU training & evaluation dependencies..."
& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements-gpu.txt") --no-deps
& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements-gpu.txt")

Write-Host "Running GPU stack verification..."
& $VenvPython (Join-Path $RepoRoot "scripts\verify_gpu_stack.py") --output (Join-Path $RepoRoot "ml\environment\environment_report_local.json")

Write-Host "Done! Activate with: .\$VenvPath\Scripts\Activate.ps1" -ForegroundColor Green
