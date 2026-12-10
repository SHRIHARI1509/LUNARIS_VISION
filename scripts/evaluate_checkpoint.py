"""Validation-only evaluator producing unified metrics, size-band recall, calibration, and latency."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_gt_polys(lbl_path: Path, width: int, height: int) -> list[dict[str, Any]]:
    if not lbl_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in lbl_path.read_text(encoding="utf-8-sig").splitlines():
        parts = ln.strip().split()
        if len(parts) < 7:
            continue
        coords = [float(v) for v in parts[1:]]
        pts = [[coords[i] * width, coords[i + 1] * height] for i in range(0, len(coords), 2)]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append({
            "bbox": [min(xs), min(ys), max(xs), max(ys)],
            "polygon": pts,
        })
    return out


def _aggregate_band_counts(per_img: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    agg: dict[str, dict[str, Any]] = {}
    for ev in per_img:
        bands = ev.get(key) or {}
        for bname, vals in bands.items():
            slot = agg.setdefault(bname, {"gt": 0, "matched": 0, "recall": None})
            slot["gt"] += int(vals.get("gt", 0))
            slot["matched"] += int(vals.get("matched", 0))
    for slot in agg.values():
        if slot["gt"] > 0:
            slot["recall"] = round(slot["matched"] / slot["gt"], 4)
    return agg


def evaluate_on_val(
    *,
    weights: Path,
    profile: str = "quick_scan",
    conf: float = 0.05,
    device: str = "cpu",
    limit: int | None = None,
    output_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    from ml.evaluation.benchmark import benchmark_inference_method
    from ml.inference.engine import LunarBoulderDetector

    ds_dir = repo_root / "scientific_data" / "prepared" / "shared_evaluation_v1"
    man_path = ds_dir / "manifest.csv"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing shared validation manifest: {man_path}")

    with man_path.open("r", encoding="utf-8", newline="") as f:
        val_rows = [r for r in csv.DictReader(f) if r.get("split") == "val"]
    if limit is not None:
        val_rows = val_rows[:limit]

    det = LunarBoulderDetector(checkpoint_path=weights, device=device, max_det=1000, repo_root=repo_root)
    images: list[np.ndarray] = []
    gts: list[list[dict[str, Any]]] = []
    gsds: list[float] = []

    for row in val_rows:
        img_p = ds_dir / row["export_image"]
        lbl_p = ds_dir / (row["export_image"].replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt")
        arr = np.array(Image.open(img_p).convert("RGB"))
        h, w = arr.shape[:2]
        images.append(arr)
        gts.append(_load_gt_polys(lbl_p, w, h))
        gsds.append(float(row.get("gsd_m_per_px") or 0.6))

    idx_iter = iter(gsds)
    bench = benchmark_inference_method(
        profile,
        lambda img: det.predict(img, profile=profile, gsd_m_per_px=next(idx_iter, None), conf=conf),
        images,
        gts,
        gsd_list=gsds,
    )

    per_img = bench.get("per_image_evaluations", [])
    total_tp = sum(int(e.get("tp", 0)) for e in per_img)
    total_fp = sum(int(e.get("fp", 0)) for e in per_img)
    total_fn = sum(int(e.get("fn", 0)) for e in per_img)
    micro_p = round(total_tp / (total_tp + total_fp), 4) if (total_tp + total_fp) else 0.0
    micro_r = round(total_tp / (total_tp + total_fn), 4) if (total_tp + total_fn) else 0.0
    micro_f1 = round((2 * micro_p * micro_r) / (micro_p + micro_r), 4) if (micro_p + micro_r) else 0.0

    detectability_summary = {
        "split": "val",
        "profile": profile,
        "recall_by_pixel_size": _aggregate_band_counts(per_img, "recall_by_pixel_size"),
        "recall_by_physical_diameter_m": _aggregate_band_counts(per_img, "recall_by_physical_diameter_m"),
    }

    ckpt_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "split": "val",
        "checkpoint": str(weights),
        "checkpoint_sha256": ckpt_sha,
        "profile": profile,
        "conf_floor": conf,
        "device": device,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "detectability": detectability_summary,
        "benchmark": {k: v for k, v in bench.items() if k != "per_image_evaluations"},
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "validation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (output_dir / "detectability_report.json").write_text(json.dumps(detectability_summary, indent=2), encoding="utf-8")
        (output_dir / "latency_benchmark.json").write_text(
            json.dumps({
                "device": device,
                "profile": profile,
                "mean_latency_ms": bench.get("mean_latency_ms"),
                "p95_latency_ms": bench.get("p95_latency_ms"),
                "peak_gpu_vram_mb": bench.get("peak_gpu_vram_mb"),
                "mean_duplicate_rate": bench.get("mean_duplicate_rate"),
            }, indent=2),
            encoding="utf-8",
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint strictly on frozen shared validation split.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--profile", default="quick_scan", choices=("quick_scan", "precision_scan", "regional_scan"))
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None, help="Optional tile cap for fast smoke verification.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    res = evaluate_on_val(
        weights=args.weights,
        profile=args.profile,
        conf=args.conf,
        device=args.device,
        limit=args.limit,
        output_dir=args.output_dir,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
