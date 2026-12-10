# Current Model Status & Quantitative Baseline (`EXP-A` / `EXP-B` / `EXP-C`)

**Source Records:** `docs/stage02b/final_model_record.json`, `docs/stage02b/exp_c_validation_benchmark.json`, `docs/stage07/FINAL_MODEL_CARD.md`.

---

## 1. Selected Fallback Model (`EXP-C`)
- **Registered ID:** `lunaris-v3-exp-c-yolo26s-seg`
- **Architecture:** Ultralytics `YOLO26s-seg` (`11,434,463` parameters, `nc=1`: `boulder`, AGPL-3.0 open-source path)
- **Local Fallback Path:** `runs/stage02b/EXP-C_yolo26s-seg_20261208T133624Z/stage2_manual/weights/best.pt` (`23,317,085` bytes)
- **SHA-256:** `373073D0B41B710206278D541D7EDC17D552C3FDAF4989C537058FA4EA9FF645`
- **Training Summary:** Stage 1 `EXP-B` (`from_scratch`, `100` ep on `4,579` mixed tiles) -> Stage 2 `EXP-C` manual fine-tuning (`553` manual tiles, `imgsz=512`, `mask_ratio=4`, `batch=4`, `AdamW`, `lr0=0.002`, `seed=42`, early-stopped ep `21`, **best ep `1`**, `451.05 s` on RTX 5070 Laptop GPU).
- **Important Head Cap:** Embedded `Segment26.max_det = 365`. Always invoke `apply_head_max_det(model, 1000)` (`LunarBoulderDetector.load()` does this automatically).

---

## 2. Historical Validation Comparison (`44` tiles, `2,803` GT, `512 px`, `max_det=709`)

| Experiment | Dataset Track | Box mAP50 | Box mAP50-95 | Raster Mask mAP50 | Raster Mask mAP50-95 | Fitness | Notes |
|---|---|---|---|---|---|---|---|
| `EXP-A` | Manual (`553` train) | `0.47772` | `0.16572` | `0.19899` | `0.04744` | `0.21316` | Pure manual `512 px` baseline |
| `EXP-B` | Mixed (`4,579` train) | **`0.62801`** | `0.22753` | `0.21310` | `0.04183` | `0.26936` | Best raw box mAP50 |
| `EXP-C` | `EXP-B` -> Manual FT | `0.60900` | **`0.23607`** | **`0.26841`** | **`0.05714`** | **`0.29320`** | Current provisional fallback |

*(Note: Historical single-use `test` run on `EXP-C` across `54` tiles / `3,536` GT recorded Box `P=0.6142`, `R=0.5889`, `mAP50=0.59298`, `mAP50-95=0.21648`, Raster Mask `mAP50=0.28664`, `mAP50-95=0.07110`. Blind `test` is now withheld in `LUNARIS-VISION`.)*

---

## 3. Integrated Vector-Polygon Benchmark & Stratified Recall (`EXP-C` on `val`)
Evaluated using `ml/evaluation/metrics.py` (`docs/stage02b/exp_c_validation_benchmark.json`):

| Inference Profile (`val`, `max_det=1000`) | Box AP50 / Best F1 | Vector Mask AP50 / Best F1 | Isotonic Mask ECE | Eq-Diam MAE | CPU Latency (`500x500`) |
|---|---|---|---|---|---|
| `quick_scan` (`standard_yolo`, op conf `0.20`) | `0.6091` / `0.6268` | `0.5153` / `0.5721` | `0.02239` (Box `0.02036`) | — | `331.1 ms` |
| `precision_scan` (`adaptive_multiscale`, op conf `0.35`) | `0.6337` / `0.6313` | `0.5505` / `0.5936` | `0.00796` (Box `0.00827`) | `0.6510 m` | `2,093.6 ms` |
| `regional_scan` (`overlapping_tiled_native`) | **UNBENCHMARKED on `val`** | **UNBENCHMARKED on `val`** | Unavailable | Unavailable | `835 ms` (`840x840` A17) |

### Stratified Box / Vector-Mask Recall by Size Band (`val`, `2,803` GT):
- `1–3 px` (`0` GT): **`null` (`UNESTABLISHED`)**
- `>3–5 px` (`919` GT): `0.4897` box / `0.4559` mask (`quick_scan`); `0.4755` / `0.4527` (`precision_scan`)
- `>5–10 px` (`1,549` GT): `0.7024` box / `0.6352` mask (`quick_scan`); `0.6553` / `0.6075` (`precision_scan`)
- `>10 px` (`335` GT): `0.6716` box / `0.6149` mask (`quick_scan`); `0.6060` / `0.5940` (`precision_scan`)

---

## 4. Why `G1` Remains `NOT_PASSED`
1. Recall is below the `>=90%` target @ `>=70%` precision on resolvable objects (`>3–5 px` and `>5–10 px`).
2. `E05` (`YOLO11s-seg` comparator) and `E01`/`E02` (`640`/`1024 px` with `mask_ratio=2`/`1`) have not been trained yet.
3. Only `3` geographic groups exist in `val` (`moon_crater0031`, `moon_crater0488`, `moon_crater0559`), making region-level generalization intervals wide.
4. `regional_scan` needs systematic `val` benchmarking (duplicate rate vs recall trade-off).
