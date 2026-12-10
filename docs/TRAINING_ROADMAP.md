# Training Roadmap — Prioritized RTX 5070 Experiment Queue

All experiments compare strictly on `shared_evaluation_v1/val` (`44` tiles, `2,803` GT) with **`max_det=1000`**. Do **not** skip directly to heavy/research models before closing **Priority 1**.

---

## Priority 1 — Core Locked Baselines (`Mandatory`)

| Exp ID | Architecture | Dataset | Resolution / Mask | Config | Objective |
|---|---|---|---|---|---|
| **`E01`** | `YOLO26s-seg` | `EXP-A` (`lunar_manual_v1`, `553` train) | `imgsz=640`, `mask_ratio=2` | `ml/configs/experiments/E01_manual_baseline.yaml` | Primary manual baseline at higher res & finer masks than `EXP-C` (`512`, `mask_ratio=4`) |
| **`E05`** | `YOLO11s-seg` | `EXP-A` (`lunar_manual_v1`, `553` train) | `imgsz=640`, `mask_ratio=2` | `ml/configs/experiments/E05_comparator_yolo11s.yaml` | Locked architectural comparator required by `TECHNICAL_LOCK.md` §3 & Gate `G1` |

```powershell
python -m ml.training.experiment_runner --exp E01 --device 0 --batch 4 --workers 4
python -m ml.training.experiment_runner --exp E05 --device 0 --batch 4 --workers 4
```

---

## Priority 2 — Small-Boulder Recall & Scale / Curriculum Optimization

| Exp ID | Architecture | Dataset | Resolution / Mask | Notes for RTX 5070 8 GB |
|---|---|---|---|---|
| **`E02`** | `YOLO26s-seg` | `EXP-A` (`553` train) | `imgsz=1024`, `mask_ratio=1` | Critical for `>3–5 px` boulder recall & mask edge fidelity. Start `--batch 2`; OOM backoff handles auto-halving. |
| **`E04`** | `YOLO26s-seg` | `EXP-B` -> `EXP-A` (`EXP-C` curriculum) | `imgsz=640`, `mask_ratio=2` | Tests full `640 px` `mask_ratio=2` Stage 1 mixed (`4,579`) -> Stage 2 manual (`553`) curriculum (`110` ep total). |
| **`E08`** | `YOLO26m-seg` | `EXP-A` (`553` train) | `imgsz=640`, `mask_ratio=2` | Capacity challenger (`YOLO26m-seg`). Watch 8 GB VRAM (`batch=2` or `4` with `amp=true`). |

```powershell
python -m ml.training.experiment_runner --exp E02 --device 0 --batch 2 --workers 4
python -m ml.training.experiment_runner --exp E04 --device 0 --batch 4 --workers 4
python -m ml.training.experiment_runner --exp E08 --device 0 --batch 2 --workers 4
```

---

## Priority 3 — Targeted Ablations & Optional Research Extensions

| Exp ID | Architecture / Focus | Prerequisite | Status |
|---|---|---|---|
| **`E03`** | Mixed-provenance `YOLO26s-seg` (`EXP-B`, `640`) | Compare coldspot benefit cleanly at `640 px` | Defined in Ultralytics runner |
| **`E06`** | Dense-small augmentation (`lunar_dense_small.yaml`) | Run if `E01`/`E02` show overfitting or low small recall | Defined in Ultralytics runner |
| **`E10`** | `YOLO26s-seg-P2` stride-4 small-object head | `yolo26s_seg_p2_arch.yaml` high-res P2 head | Defined (`batch=2` on 8 GB) |
| **`E07`** | Inference profile & OOF calibration suite (`quick_scan` / `regional_scan` / `precision_scan`) | Run against best `val` checkpoint via `scripts/evaluate_checkpoint.py` | Mandatory before packaging |
| **`E09`/`E11`/`E12`** | BoulderNet Mask R-CNN / RF-DETR-Seg / WBF Ensemble | Optional separate frameworks (`NotImplementedError` in core Ultralytics runner; needs dedicated backend/deps) | Secondary research only |

---

## Post-Training Evaluation & Packaging Checklist (Per Candidate)
1. Validate at `max_det=1000`, saving both `quick_scan`, `regional_scan`, and `precision_scan` metrics on `val` (`44` tiles).
2. Fit OOF Leave-One-Group-Out calibration (`raw` vs `platt` vs `isotonic`) ONLY on `val` (`3` geo groups).
3. Run `scripts/package_model_delivery.py --run-dir <run> --exp <ID> --out dist/<ID>_delivery`.
