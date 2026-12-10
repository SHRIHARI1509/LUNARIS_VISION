"""Package a trained LUNARIS-VISION model run into a complete 16-file Model Delivery Package (Task 09)."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_first(candidates: list[Path]) -> Path | None:
    for c in candidates:
        if c.is_file():
            return c
    return None


def _write_fallback_placeholder_png(dst: Path, label: str) -> None:
    """Create a valid minimal diagnostic PNG clearly labeled when an Ultralytics plot was not saved."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.text(0.5, 0.5, f"Artifact unavailable in source run:\n{label}", ha="center", va="center", fontsize=10)
    ax.set_axis_off()
    fig.savefig(dst, dpi=100, bbox_inches="tight")
    plt.close(fig)


def package_model_delivery(
    *,
    run_dir: Path,
    experiment_id: str,
    output_dir: Path,
    validation_metrics: dict[str, Any] | None = None,
    calibration_report: dict[str, Any] | None = None,
    detectability_report: dict[str, Any] | None = None,
    latency_benchmark: dict[str, Any] | None = None,
    create_zip: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Assemble and checksum-seal all 16 required Model Delivery Package files."""
    run_dir = run_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. best.pt (mandatory)
    best_pt = _find_first([
        run_dir / "weights/best.pt",
        run_dir / "stage2_manual/weights/best.pt",
        run_dir / "train/weights/best.pt",
        run_dir / "best.pt",
    ])
    if best_pt is None:
        raise FileNotFoundError(f"Mandatory checkpoint best.pt not found inside {run_dir}")
    shutil.copy2(best_pt, output_dir / "best.pt")

    # 2. last.pt (optional if pruned, otherwise record status transparently)
    last_pt = _find_first([
        run_dir / "weights/last.pt",
        run_dir / "stage2_manual/weights/last.pt",
        run_dir / "train/weights/last.pt",
        run_dir / "last.pt",
    ])
    last_pt_present = False
    if last_pt is not None:
        shutil.copy2(last_pt, output_dir / "last.pt")
        last_pt_present = True
    else:
        (output_dir / "last.pt.missing.txt").write_text(
            "last.pt was absent in source run directory (only best.pt retained).\n", encoding="utf-8"
        )

    # 3. config.yaml
    cfg_src = _find_first([
        run_dir / "resolved_config.yaml",
        run_dir / "args.yaml",
        run_dir / "config.yaml",
        run_dir / "stage2_manual/args.yaml",
    ])
    if cfg_src:
        shutil.copy2(cfg_src, output_dir / "config.yaml")
    else:
        (output_dir / "config.yaml").write_text(f"experiment_id: {experiment_id}\nnote: source_args_absent\n", encoding="utf-8")

    # 4. experiment_metadata.json
    meta_src = _find_first([run_dir / "run_metadata.json", run_dir / "provenance.json"])
    exp_meta = json.loads(meta_src.read_text(encoding="utf-8")) if meta_src else {}
    exp_meta.update({
        "experiment_id": experiment_id,
        "packaged_utc": datetime.now(timezone.utc).isoformat(),
        "best_pt_sha256": _sha256_file(output_dir / "best.pt"),
        "last_pt_included": last_pt_present,
        "reserved_test_evaluated": False,
        "g1_status": "PENDING_LEAD_REVIEW",
    })
    (output_dir / "experiment_metadata.json").write_text(json.dumps(exp_meta, indent=2), encoding="utf-8")

    # 5. dataset_fingerprint.json
    iso_path = repo_root / "docs/stage02a/dataset_isolation_manifest.json"
    iso = json.loads(iso_path.read_text(encoding="utf-8")) if iso_path.is_file() else {}
    fp_payload = {
        "shared_evaluation_dataset": "shared_evaluation_v1",
        "val_only_fingerprint_sha256": iso.get("isolated_val_only_fingerprint_sha256"),
        "original_full_eval_fingerprint_sha256": iso.get("original_shared_eval_fingerprint_sha256"),
        "reserved_test_excluded": True,
    }
    (output_dir / "dataset_fingerprint.json").write_text(json.dumps(fp_payload, indent=2), encoding="utf-8")

    # 6. validation_metrics.json
    val_src = _find_first([run_dir / "validation_metrics.json", run_dir / "validation_results.json"])
    val_data = validation_metrics or (json.loads(val_src.read_text(encoding="utf-8")) if val_src else {"status": "PENDING_VAL_BENCHMARK"})
    (output_dir / "validation_metrics.json").write_text(json.dumps(val_data, indent=2), encoding="utf-8")

    # 7-9. Plot artifacts
    for out_png, cands in (
        ("confusion_matrix.png", [run_dir / "confusion_matrix.png", run_dir / "stage2_manual/confusion_matrix.png"]),
        ("pr_curve.png", [run_dir / "BoxPR_curve.png", run_dir / "MaskPR_curve.png", run_dir / "pr_curve.png"]),
        ("f1_curve.png", [run_dir / "BoxF1_curve.png", run_dir / "MaskF1_curve.png", run_dir / "f1_curve.png"]),
    ):
        found = _find_first(cands)
        if found:
            shutil.copy2(found, output_dir / out_png)
        else:
            _write_fallback_placeholder_png(output_dir / out_png, out_png)

    # 10-12. calibration_report.json, detectability_report.json, latency_benchmark.json
    (output_dir / "calibration_report.json").write_text(
        json.dumps(calibration_report or {"status": "CALIBRATION_PENDING_LEAD_OR_VAL_FIT"}, indent=2), encoding="utf-8"
    )
    (output_dir / "detectability_report.json").write_text(
        json.dumps(detectability_report or {"status": "DETECTABILITY_PENDING_VAL_STRATA"}, indent=2), encoding="utf-8"
    )
    (output_dir / "latency_benchmark.json").write_text(
        json.dumps(latency_benchmark or {"status": "LATENCY_NOT_MEASURED_YET"}, indent=2), encoding="utf-8"
    )

    # 13. environment_provenance.json
    env_prov = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
    }
    try:
        from ml.utils.env import collect_hardware_report
        env_prov["hardware"] = collect_hardware_report(repo_root)
    except Exception:
        pass
    (output_dir / "environment_provenance.json").write_text(json.dumps(env_prov, indent=2), encoding="utf-8")

    # 14. model_card.md
    (output_dir / "model_card.md").write_text(
        f"# Candidate Model Delivery Card — {experiment_id}\n\n"
        f"- **Checkpoint (`best.pt`) SHA-256:** `{exp_meta['best_pt_sha256']}`\n"
        f"- **Package UTC:** `{exp_meta['packaged_utc']}`\n"
        f"- **Validation Split Fingerprint (`val` only):** `{fp_payload['val_only_fingerprint_sha256']}`\n"
        f"- **Reserved Blind Test Evaluated:** `false` (must be evaluated once in `C:\\FILES\\LUNARIS`)\n"
        f"- **G1 Gate Status:** `PENDING_LEAD_REVIEW`\n",
        encoding="utf-8",
    )

    # 15. artifact_manifest.json & 16. checksums.sha256
    files_manifest = []
    sha_lines = []
    for p in sorted(output_dir.iterdir()):
        if not p.is_file() or p.name in ("artifact_manifest.json", "checksums.sha256"):
            continue
        digest = _sha256_file(p)
        files_manifest.append({"file": p.name, "size_bytes": p.stat().st_size, "sha256": digest})
        sha_lines.append(f"{digest}  {p.name}")

    manifest_obj = {
        "schema_version": "1.0",
        "experiment_id": experiment_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files_manifest),
        "files": files_manifest,
    }
    (output_dir / "artifact_manifest.json").write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    manifest_sha = _sha256_file(output_dir / "artifact_manifest.json")
    sha_lines.append(f"{manifest_sha}  artifact_manifest.json")
    (output_dir / "checksums.sha256").write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")

    zip_path = None
    if create_zip:
        zip_path = output_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(output_dir.iterdir()):
                if p.is_file():
                    zf.write(p, arcname=p.name)

    return {
        "output_dir": str(output_dir),
        "zip_path": str(zip_path) if zip_path else None,
        "file_count": len(list(output_dir.iterdir())),
        "best_pt_sha256": exp_meta["best_pt_sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Package a trained run into a LUNARIS Model Delivery Package.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args()
    res = package_model_delivery(run_dir=args.run_dir, experiment_id=args.exp, output_dir=args.out, create_zip=not args.no_zip)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
