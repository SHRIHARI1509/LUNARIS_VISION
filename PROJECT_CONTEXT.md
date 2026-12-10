# LUNARIS-VISION — Project Context & Downstream Mission Impact

## 1. Competition & Identity
- **Competition:** STARFORGE Software Finals
- **Problem Statement:** **SW-1 — Lunar Boulder Hazard Mapper**
- **Team:** **CYBERPUNK**
- **Product:** **LUNARIS V3.1 Finals Edition** — a ground-based lunar boulder mapping and pre-mission landing/rover decision-support workstation (NOT onboard flight software or flight safety certification).

---

## 2. Why AI Model Training Was Isolated Into `LUNARIS-VISION`
The full LUNARIS V3.1 application spans seven stages (`01` Data Engineering, `02` AI Perception, `03` Geospatial/Hazard/Uncertainty/Photometry/Population Engines, `04` FastAPI Backend & Storage, `05` CesiumJS/Next.js Mission Control UI, `06` SE(2) Landing Optimization, Monte Carlo Exposure & Rover A* Pathfinding, `07` System Convergence & Validation).

All application stages beyond AI training are operationally integrated in the main repository. Isolating Stage 01/02 into `LUNARIS-VISION` allows GPU training iteration on the **NVIDIA RTX 5070 Laptop GPU (8 GB VRAM)** without modifying geospatial CRSs, backend OpenAPI schemas, frontend WebGL views, or runtime databases—and keeps the blind held-out `test/` evaluation split strictly separated from training tuning.

---

## 3. Full Architecture & Downstream Role of Perception

```
Orbital LROC NAC Imagery (IAU_2015:30100, e.g. 0.6 m/px)
   │
   ▼
[Stage 02: LUNARIS-VISION Model (LunarBoulderDetector)]
   ├─ Mask polygons + bounding boxes + raw confidences + pixel scale
   │
   ├─► [Stage 03A/B Geometry]  Project outlines to lunar metric coordinates
   │                            Compute Eq. Circular Diameter & Max Feret Diameter
   ├─► [Stage 03C Hazards]     10x10 m moving-window centroid density & polygon union rock abundance
   ├─► [Stage 03D Uncertainty] Per-checkpoint OOF calibration & size-band detectability gating
   └─► [Stage 06 Mission]      Lander SE(2) footprint clearance, Monte Carlo P(H)/P(U), Rover A* inflation
```

---

## 4. How Your Model Metrics Directly Affect Downstream Modules

1. **Recall & Small-Boulder Sensitivity (`>3–5 px` and `>5–10 px` bands):**
   - Missed boulders appear in downstream SE(2) landing footprint analysis and rover A* planning as clear terrain unless the detectability layer flags `<5 px` as unresolved/unknown. Higher recall on resolvable rocks (`>=90%` engineering target at `>=70%` precision) shrinks blind spots and directly improves landing hazard safety.
2. **Precision & False Positives:**
   - False positives (e.g., crater rims, shadow edges, noise) artificially inflate `10x10 m` hazard density and rock abundance, shrinking feasible lander sites and forcing unnecessary rover detours.
3. **Mask Boundary Fidelity (`Vector Mask AP50` & `Eq-Diam MAE`):**
   - LUNARIS hazard tiers use metric size cutoffs (`<2 m`, `2–4 m`, `>4 m`). Loose or clipped segmentation masks distort equivalent diameter and maximum Feret diameter, misclassifying safe vs caution vs high-hazard cells and distorting union-polygon rock abundance.
4. **Deduplication on Overlapping/Tiled Inference:**
   - Duplicate detections at tile seams double-count boulder centroids inside moving windows and inflate density maps. Tile-stitching deduplication (`regional_scan`, `precision_scan`) must remain tuned and benchmarked on `val`.
5. **Confidence Calibration (`ECE` & `Brier Score`):**
   - `DetectionConfidenceIntelligence` maps raw model scores to out-of-fold empirical match probabilities per `(checkpoint_sha256, profile_id)`. Whenever you replace `EXP-C`, Stage 03D rejects old calibrators (`CHECKPOINT_MISMATCH`) until your new checkpoint ships fresh `val` reliability curves.
6. **Inference Latency & `max_det` Head Limit:**
   - Dense lunar scenes contain up to `~709` boulders per `500x500 px` tile. Ensure checkpoints support `apply_head_max_det(model, 1000)` and respect reasonable latency budgets for interactive backend scans.

---

## 5. Teammate Responsibilities vs Out-of-Scope Boundaries

| In Scope (`LUNARIS-VISION`) | Out of Scope (Stays in Main `LUNARIS` Repo) |
|---|---|
| Execute `E01`, `E05`, `E02`, `E04`, `E08` (and optional `E10`/`E06`) on GPU | Backend FastAPI endpoints, PostgreSQL/PostGIS, Supabase auth, R2 storage |
| Benchmark `quick_scan`, `precision_scan`, `regional_scan` on frozen `val` (`44` tiles) | Frontend Next.js UI, CesiumJS globe, DEM 3D terrain mesh |
| Generate OOF confidence calibration & size-band detectability reports | SE(2) landing optimization, Monte Carlo risk, rover A*, Stage 03E/03F science |
| Inspect/adjudicate annotation quality locally via `ml/review_app` (separate revision track) | Accessing or tuning on withheld blind `test/` tiles (`54` tiles) |
| Package winners into the 16-file Model Delivery Package (`scripts/package_model_delivery.py`) | Final single-use `test/` verification & formal `G1`–`G7` release sign-off |
