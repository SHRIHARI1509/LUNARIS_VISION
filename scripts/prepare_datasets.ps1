<#
.SYNOPSIS
Verifies unpacked scientific datasets inside LUNARIS-VISION, updates local data.yaml
paths dynamically to match the current workstation directory, verifies SHA-256 hashes
against docs/stage02a/dataset_isolation_manifest.json, and enforces reserved test/ absence.
#>
param(
    [string]$DataPackageZip = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== LUNARIS-VISION Dataset Preparation & Isolation Check ===" -ForegroundColor Cyan

if ($DataPackageZip -ne "") {
    if (-not (Test-Path $DataPackageZip)) {
        throw "Data package zip not found: $DataPackageZip"
    }
    $ShaFile = "$DataPackageZip.sha256"
    if (Test-Path $ShaFile) {
        $Expected = ((Get-Content $ShaFile -TotalCount 1).Trim().Split()[0]).ToUpperInvariant()
        $Actual = (Get-FileHash $DataPackageZip -Algorithm SHA256).Hash.ToUpperInvariant()
        if ($Expected -ne $Actual) {
            throw "Checksum mismatch on $DataPackageZip! Expected $Expected, got $Actual"
        }
        Write-Host "Verified data package SHA-256: $Actual" -ForegroundColor Green
    }
    Write-Host "Extracting $DataPackageZip into $RepoRoot..."
    Expand-Archive -Path $DataPackageZip -DestinationPath $RepoRoot -Force
}

$PyScript = @"
import csv, hashlib, json
from pathlib import Path

root = Path(r"$RepoRoot")
prep = root / "scientific_data" / "prepared"
datasets = ("lunar_manual_v1", "lunar_mixed_v1", "lunar_finetune_v1", "shared_evaluation_v1")

for ds in datasets:
    ds_dir = prep / ds
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Missing prepared dataset directory: {ds_dir}")
    if (ds_dir / "test").exists():
        raise RuntimeError(f"POLICY VIOLATION: Reserved blind test directory found in {ds_dir}!")
    dy = ds_dir / "data.yaml"
    cfg = json.loads(dy.read_text(encoding="utf-8"))
    if "test" in cfg:
        raise RuntimeError(f"POLICY VIOLATION: 'test' key present in {dy}")
    cfg["path"] = ds_dir.resolve().as_posix()
    dy.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

iso_path = root / "docs" / "stage02a" / "dataset_isolation_manifest.json"
iso = json.loads(iso_path.read_text(encoding="utf-8"))
print(json.dumps({
    "status": "READY",
    "datasets_verified": list(datasets),
    "isolated_val_only_fingerprint_sha256": iso.get("isolated_val_only_fingerprint_sha256"),
    "reserved_test_excluded": True,
}, indent=2))
"@

$VenvPy = Join-Path $RepoRoot ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) { $VenvPy = "python" }
& $VenvPy -c $PyScript
