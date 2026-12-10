# Experiment Registry (`E00`–`E12`) & Legacy Baseline Mapping

**Machine Registry:** `ml/configs/experiments/experiment_registry.json`  
**Primary Baseline:** `E01` · **Locked Comparator:** `E05` · **Current Fallback:** `EXP-C`

---

## 1. Historical Pre-Handover Runs (`512 px`, `runs/stage02b/`)
- **`EXP-A` (`lunar_manual_v1`):** Pure manual baseline (`553` train, `512 px`). `val` Box mAP50 `0.47772`, Mask mAP50 `0.19899`, Fitness `0.21316`.
- **`EXP-B` (`lunar_mixed_v1`):** Mixed coldspots + manual (`4,579` train, `from_scratch_yaml`, `512 px`). `val` Box mAP50 `0.62801`, Mask mAP50 `0.21310`, Fitness `0.26936`.
- **`EXP-C` (`EXP-B` -> `lunar_finetune_v1` stage2 manual):** Early stopped ep `21` (best ep `1`). `val` Box mAP50 `0.60900`, Mask mAP50 `0.26841`, Fitness `0.29320`. Active provisional fallback.

---

## 2. Full `E00`–`E12` Experiment Matrix

| ID | Model | Dataset Key | `imgsz` / `mask_ratio` | Epochs | Runner Support | Priority |
|---|---|---|---|---|---|---|
| `E00` | `yolo26n-seg.pt` | `synthetic_smoke` | `640` / `2` | `2` | Full (`CPU`/`GPU`) | Smoke check only |
| `E01` | `yolo26s-seg.pt` | `EXP-A` (`lunar_manual_v1`) | `640` / `2` | `100` | Full (`GPU`) | **P1 — Run First** |
| `E02` | `yolo26s-seg.pt` | `EXP-A` (`lunar_manual_v1`) | `1024` / `1` | `100` | Full (`GPU`) | **P2 — Small Objects** |
| `E03` | `yolo26s-seg.pt` | `EXP-B` (`lunar_mixed_v1`) | `640` / `2` | `100` | Full (`GPU`) | P3 |
| `E04` | `yolo26s-seg.pt` | `EXP-C` (`EXP-B` -> `EXP-A`) | `640` / `2` | `110` | Full (`GPU`) | **P2 — Curriculum** |
| `E05` | `yolo11s-seg.pt` | `EXP-A` (`lunar_manual_v1`) | `640` / `2` | `100` | Full (`GPU`) | **P1 — Comparator** |
| `E06` | `yolo26s-seg.pt` | `EXP-A` + `lunar_dense_small.yaml` | `640` / `2` | `100` | Full (`GPU`) | P3 |
| `E07` | Eval/Calib suite | `shared_evaluation_v1/val` | `640` / profile | — | `evaluate_checkpoint.py` | Mandatory on winners |
| `E08` | `yolo26m-seg.pt` | `EXP-A` (`lunar_manual_v1`) | `640` / `2` | `100` | Full (`GPU`) | **P2 — Capacity** |
| `E09` | `bouldernet_mask_rcnn` | `EXP-A` (`Zenodo 8171052`) | `512` | — | Optional adapter (`NotImplementedError` default) | Research only |
| `E10` | `yolo26s-seg-p2` | `EXP-A` (`yolo26s_seg_p2_arch.yaml`) | `1024` / `1` | `100` | Full (`GPU`) | P3 — High-Res P2 |
| `E11` | `rf_detr_seg` | `EXP-A` | `560` | — | Optional adapter (`NotImplementedError` default) | Research only |
| `E12` | Weighted Box Fusion | Top validated checkpoints | Multi | — | Optional post-proc | Research only |
