# LUNARIS-VISION — Independent Lunar Boulder Segmentation & Training Workspace

**Team CYBERPUNK · STARFORGE Software Finals · SW-1: Lunar Boulder Hazard Mapper**  
**Purpose:** Standalone, self-contained AI perception, training, calibration, evaluation, and model packaging repository isolated for GPU model development on **NVIDIA RTX 5070 Laptop GPU (8 GB VRAM)**.

---

## 1. Repository Role & Isolation Guarantee

- **Main Application (`LUNARIS`):** Complete Stage 03–07 geospatial hazard engine, FastAPI backend, Mission Control UI, landing pose optimizer, rover pathfinder, and held-out blind evaluation harness. Remains protected and untouched during model optimization.
- **This Repository (`LUNARIS-VISION`):** Extracted Stage 01/02 training, dataset audit, annotation review tooling, inference profiles, vector-polygon evaluation, confidence calibration, detectability analysis, and model delivery packaging.
- **Blind Test Isolation:** All reserved `test/` image and label files (`54` tiles across `moon_crater0335`, `moon_crater0472`, `moon_fresh3`) are physically excluded from `LUNARIS-VISION` and removed from dataset YAML configurations. All development and model selection occur strictly on `val` (`44` tiles across `3` geographic groups).

---

## 2. Quick Start (RTX 5070 Laptop GPU, Windows)

1. **Create standalone GPU environment:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_env.ps1
   .\.venv-gpu\Scripts\Activate.ps1
   ```
2. **Verify CUDA, PyTorch 2.11+cu128 & Ultralytics 8.4.226:**
   ```powershell
   python scripts\verify_gpu_stack.py --require-cuda
   ```
3. **Prepare and verify isolated datasets (after unpacking data bundle if cloned fresh):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\prepare_datasets.ps1
   ```
4. **Run automated self-containment & isolation tests:**
   ```powershell
   python scripts\verify_self_contained.py
   pytest tests/ -q
   ```
5. **Run prioritized experiments (`E01` manual baseline, `E05` YOLO11s comparator):**
   ```powershell
   python -m ml.training.experiment_runner --exp E01 --device 0
   python -m ml.training.experiment_runner --exp E05 --device 0
   ```
6. **Evaluate on frozen validation split & build 16-file Model Delivery Package:**
   ```powershell
   python scripts\evaluate_checkpoint.py --weights runs\<run>\weights\best.pt --profile quick_scan --device 0 --output-dir runs\<run>\eval_val
   python scripts\package_model_delivery.py --run-dir runs\<run> --exp E01 --out dist\E01_delivery
   ```

---

## 3. Reading Order for Teammates

1. [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md) — Competition background, full system impact, and scope boundaries
2. [`docs/TRAINING_HANDOVER.md`](docs/TRAINING_HANDOVER.md) — Current baseline stopping point and immediate objectives
3. [`docs/CURRENT_MODEL_STATUS.md`](docs/CURRENT_MODEL_STATUS.md) — Actual `EXP-A` / `EXP-B` / `EXP-C` metrics and `G1` blockers
4. [`docs/GPU_SETUP_GUIDE.md`](docs/GPU_SETUP_GUIDE.md) — RTX 5070 8 GB setup, dependencies, and OOM-safe settings
5. [`docs/TRAINING_ROADMAP.md`](docs/TRAINING_ROADMAP.md) — Prioritized experiments (`E01` -> `E05` -> `E02`/`E04`/`E08`)
6. [`docs/DATASET_DOCUMENTATION.md`](docs/DATASET_DOCUMENTATION.md) — Splits, provenance, `25`-tile disagreement status, test isolation
7. [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) & [`docs/MODEL_ACCEPTANCE_CRITERIA.md`](docs/MODEL_ACCEPTANCE_CRITERIA.md) — Validation rules and Gate `G1`
8. [`docs/MODEL_DELIVERY_CONTRACT.md`](docs/MODEL_DELIVERY_CONTRACT.md) — Required 16-file Model Delivery Package format
9. [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) — Known pitfalls (`sm_120`, `max_det=365`, VRAM limits, `CHECKPOINT_MISMATCH`)
