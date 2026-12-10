"""Isolation, confidence/detectability extraction, data package, and model delivery tests."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from ml.utils.env import get_repo_root


class DeliveryAndIsolationTests(unittest.TestCase):
    def test_01_self_contained_imports_and_no_parent_repo_references(self):
        from scripts.verify_self_contained import run_self_containment_checks

        root = get_repo_root()
        res = run_self_containment_checks(root)
        self.assertTrue(res["passed"], msg=json.dumps(res, indent=2))
        self.assertTrue(res["imported_inside_root"])
        self.assertEqual(res["import_violations"], [])
        self.assertEqual(res["test_dirs_found"], [])

    def test_02_reserved_test_split_physically_excluded_and_val_fingerprint_matches(self):
        root = get_repo_root()
        iso = json.loads((root / "docs/stage02a/dataset_isolation_manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(iso["reserved_test_excluded"])
        expected_val_fp = iso["isolated_val_only_fingerprint_sha256"]

        for ds_name in ("lunar_manual_v1", "lunar_mixed_v1", "lunar_finetune_v1", "shared_evaluation_v1"):
            ds_dir = root / "scientific_data/prepared" / ds_name
            self.assertFalse((ds_dir / "test").exists(), f"test/ leaked into {ds_name}")
            dy = json.loads((ds_dir / "data.yaml").read_text(encoding="utf-8"))
            self.assertNotIn("test", dy)
            with (ds_dir / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertFalse(any(r.get("split") == "test" for r in rows), f"test rows found in {ds_name}/manifest.csv")
            val_rows = [r for r in rows if r.get("split") == "val"]
            self.assertEqual(len(val_rows), 44)
            self.assertEqual(iso["datasets"][ds_name]["val_only_fingerprint_sha256"], expected_val_fp)

    def test_03_extracted_confidence_and_detectability_enforce_checkpoint_guard(self):
        from ml.evaluation.confidence import DetectionConfidenceIntelligence
        from ml.evaluation.detectability import DetectabilityRegistry

        root = get_repo_root()
        ci = DetectionConfidenceIntelligence.from_workspace(root)
        det_reg = DetectabilityRegistry.from_workspace(root)
        exp_c_sha = "373073d0b41b710206278d541d7edc17d552c3fdaf4989c537058fa4ea9ff645"

        ok = ci.calibrate_score(0.35, checkpoint_sha256=exp_c_sha, profile_id="precision_scan")
        self.assertTrue(ok.applicable)
        self.assertIsNotNone(ok.confidence_calibrated)

        mismatch = ci.calibrate_score(0.35, checkpoint_sha256="0" * 64, profile_id="precision_scan")
        self.assertFalse(mismatch.applicable)
        self.assertEqual(mismatch.applicability_status, "CHECKPOINT_MISMATCH")
        self.assertIsNone(mismatch.confidence_calibrated)

        band = det_reg.evaluate(
            checkpoint_sha256=exp_c_sha,
            profile_id="quick_scan",
            source_gsd_m_per_px=0.6,
            required_diameter_m=2.0,
        )
        self.assertEqual(band.pixel_band, "gt_3_to_5px")
        self.assertFalse(band.detectability_supported)

    def test_04_model_delivery_packager_creates_sealed_16_artifact_package(self):
        from scripts.package_model_delivery import package_model_delivery

        root = get_repo_root()
        exp_c_dir = root / "runs/stage02b/EXP-C_yolo26s-seg_20261208T133624Z"
        if not (exp_c_dir / "stage2_manual/weights/best.pt").is_file():
            self.skipTest("EXP-C best.pt excluded or absent in clean checkout")

        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "EXP-C_delivery"
            res = package_model_delivery(
                run_dir=exp_c_dir,
                experiment_id="EXP-C",
                output_dir=pkg_dir,
                repo_root=root,
            )
            self.assertTrue(Path(res["zip_path"]).is_file())
            for req in (
                "best.pt",
                "config.yaml",
                "experiment_metadata.json",
                "dataset_fingerprint.json",
                "validation_metrics.json",
                "confusion_matrix.png",
                "pr_curve.png",
                "f1_curve.png",
                "calibration_report.json",
                "detectability_report.json",
                "latency_benchmark.json",
                "environment_provenance.json",
                "model_card.md",
                "artifact_manifest.json",
                "checksums.sha256",
            ):
                self.assertTrue((pkg_dir / req).is_file(), f"Missing delivery artifact: {req}")

            manifest = json.loads((pkg_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(manifest["files"]), 14)
            # Verify SHA-256 listed for best.pt matches actual file
            best_entry = next(f for f in manifest["files"] if f["file"] == "best.pt")
            self.assertEqual(
                best_entry["sha256"],
                hashlib.sha256((pkg_dir / "best.pt").read_bytes()).hexdigest(),
            )
            with zipfile.ZipFile(res["zip_path"], "r") as zf:
                self.assertIn("artifact_manifest.json", zf.namelist())
                self.assertIn("checksums.sha256", zf.namelist())
