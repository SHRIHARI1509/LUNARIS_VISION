# Scientific Evaluation Protocol (`LUNARIS-VISION`)

---

## 1. Strict Validation-Only Rule (Blind Test Isolation)
- Every model experiment in `LUNARIS-VISION` is tuned, calibrated, thresholded, and ranked **exclusively on `shared_evaluation_v1/val`** (`44` tiles, `2,803` GT polygons, `3` geographic groups: `moon_crater0031`, `moon_crater0488`, `moon_crater0559`).
- **Isolated `val`-Only Fingerprint (`SHA-256`):** `3da0eccaed5be4a1e98cf361c6b2e90c113439501b75ba58f1251d745923fed7`
- Reserved blind `test/` tiles (`54` tiles across `moon_crater0335`, `moon_crater0472`, `moon_fresh3`) are excluded from this repository. The Lead Engineer runs final blind evaluation **once** inside `C:\FILES\LUNARIS` on the selected winning candidate.

---

## 2. Standard Evaluation Settings (`Zero Silent Truncation`)
- **Required Runtime `max_det`:** `1000` (must override any embedded head `max_det=365` via `apply_head_max_det`).
- **Benchmark Both Ultralytics Raster Metrics & Vector Polygon Metrics:**
  - `ml/evaluation/metrics.py` matches actual shapely vector polygons at `IoU >= 0.50` across pixel bands (`<=5 px`, `5–10 px`, `10–20 px`, `>20 px`) and physical bands (`<1 m`, `1–2 m`, `2–4 m`, `>4 m` using tile GSD).
  - Always report stratified recall for `1–3 px`, `>3–5 px`, `>5–10 px`, and `>10 px` separately (`EXP-C` had `0` GT in `1–3 px`, which stays `null`).

---

## 3. Inference Profiles (`LunarBoulderDetector`)
Compare all candidate winners across all three production profiles on `val`:
1. **`quick_scan`** (`standard_yolo`, `imgsz=640`, default `conf=0.25`, `iou=0.70`)
2. **`regional_scan`** (`overlapping_tiled_native`, `tile_size=512`, `overlap_ratio=0.25`) — **verify tile-seam deduplication duplicate rate explicitly!**
3. **`precision_scan`** (`adaptive_multiscale`, multiscale tiled + global refinement)

---

## 4. Confidence Calibration Protocol
- Fit out-of-fold (Leave-One-Group-Out across the `3` `val` geographic groups) **Platt scaling** and **Isotonic regression** strictly on matched validation predictions.
- Report `Raw ECE`, `Calibrated ECE`, `Raw Brier`, and `Calibrated Brier`.
- Never copy `EXP-C` calibration files onto new weights (`DetectionConfidenceIntelligence` raises `CHECKPOINT_MISMATCH` if hashes differ).
