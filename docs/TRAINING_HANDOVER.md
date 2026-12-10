# Training Handover Guide

**Baseline Fallback Active:** `EXP-C` (`lunaris-v3-exp-c-yolo26s-seg`)  
**Formal Gate G1 Status:** **`NOT_PASSED`** (`EXP-C` stays operational fallback only)

---

## 1. Completed Before Extraction
1. **Stage 01A–01C Scientific Data Engineering (`G0_PASSED` on `rix`/`oxo` track):**
   - Audited `4,976` BOULDERING 2024 images across Moon/Mars/Earth; isolated `4,678` clean lunar tiles (`553` published manual + `4,016` model-assisted coldspots + `98` independently reviewed manual + `10` empty coldspots verified; `1` quarantined).
   - Built leakage-free geographic split `v2` (`55` groups, `0` cross-split spatial overlaps, `0` cross-split duplicates, `0` coldspots in `val`/`test`).
   - Exported versioned datasets: `lunar_manual_v1`, `lunar_mixed_v1`, `lunar_finetune_v1`, `shared_evaluation_v1`.
2. **Stage 02B Baseline Training (`EXP-A`, `EXP-B`, `EXP-C` at `512 px`):**
   - Trained `EXP-A`, `EXP-B`, and two-stage warm-start `EXP-C` on RTX 5070 Laptop GPU (`8 GB`).
   - Built vector-polygon benchmark (`ml/evaluation/metrics.py`), `LunarBoulderDetector` checkpoint-agnostic interface (`ml/inference/engine.py`), and `EXP-C` OOF calibration & detectability curves (`docs/stage02b/exp_c_validation_benchmark.json`).

---

## 2. Exact Current Stopping Point & Outstanding Gaps
1. **Formal Gate `G1` NOT PASSED:**
   - `EXP-C` missed `>=90%` recall at `>=70%` precision across resolvable bands (`>3–5 px` box recall `48.97%`, `>5–10 px` box recall `70.24%` in `standard_yolo`).
   - `E01` (`YOLO26s-seg` manual baseline at `640 px`, `mask_ratio=2`) and **`E05` (`YOLO11s-seg` locked comparator at `640 px`)** have **not been executed yet**.
   - High-resolution small-object experiments **`E02` (`1024 px`, `mask_ratio=1`)** and full two-stage **`E04` (`640 px`)** remain unrun.
   - `regional_scan` (`overlapping_tiled_native`) was **not benchmarked** on shared `val` tiles yet.
2. **Annotation Track Disagreement Unresolved (`0/25` eval reconciled):**
   - `rix`/`oxo` approved `192/192` tiles; `local_idxy` approved `153/192` (`39` rejected; `25` eval + `14` train disagreements preserved untouched in `scientific_data/manifests/review/`).

---

## 3. Immediate Actions for GPU Workstation
1. Complete setup (`scripts/setup_gpu_env.ps1` -> `scripts/verify_gpu_stack.py --require-cuda` -> `scripts/prepare_datasets.ps1`).
2. Run **Priority 1 (`E01`, `E05`)** under identical `shared_evaluation_v1/val` benchmark (`max_det=1000`, `imgsz=640`, seed `42`).
3. Run **Priority 2 (`E02`, `E04`, `E08`)** if recall on `>3–5 px` boulders remains below target.
4. Package top validation candidate(s) using `scripts/evaluate_checkpoint.py` and `scripts/package_model_delivery.py` and deliver to the Lead Engineer for single-use blind testing & integration into `LUNARIS`.
