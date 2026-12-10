# Troubleshooting Guide (`RTX 5070 · Windows · LUNARIS-VISION`)

---

## 1. RTX 5070 Laptop GPU (`sm_120` Blackwell) CUDA / Kernel Errors
- **Symptom:** `CUDA error: no kernel image is available for execution on the device` or `torch.cuda.is_available() == False`.
- **Fix:** RTX 50-series GPUs require **CUDA 12.8** PyTorch wheels (`torch==2.11.0+cu128`). Standard PyPI `pip install torch` may pull an older CUDA build. Re-run:
  ```powershell
  pip install "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128 --force-reinstall
  python scripts\verify_gpu_stack.py --require-cuda
  ```

## 2. Prediction Count Capped at `365` Detections on Dense Tiles
- **Symptom:** A dense LROC NAC tile (>400 boulders) stops at `365` boxes even when passing `max_det=1000`.
- **Cause:** Ultralytics `Segment26` stores an embedded head `self.max_det = 365` attribute inside the saved checkpoint architecture.
- **Fix:** Always call `apply_head_max_det(model, 1000)` before validation/prediction (`LunarBoulderDetector` and `evaluate_checkpoint.py` handle this automatically).

## 3. CUDA Out-Of-Memory (`8 GB VRAM` Limit on `imgsz=1024` / `E02` / `E08` / `E10`)
- **Symptom:** `torch.OutOfMemoryError: CUDA out of memory` during epoch 1 or validation plot rendering.
- **Fix:** Start `--batch 2` for `1024 px` (`E02`, `E10`) or `yolo26m-seg` (`E08`), ensure `--amp` / `amp: true` stays enabled, and rely on `_train_with_oom_backoff()` in `ml/training/experiment_runner.py`. Close browser/GPU-heavy desktop apps to free `~0.5–1 GB` WDDM VRAM overhead.

## 4. `FileNotFoundError` or Wrong Path in `data.yaml` After Moving/Cloning Repo
- **Symptom:** Ultralytics cannot find `train/images` or resolves `datasets_dir` outside the workspace.
- **Fix:** Run `powershell -ExecutionPolicy Bypass -File scripts\prepare_datasets.ps1`, which rewrites `path` cleanly to your workstation's `Resolve-Path` AND verifies `test/` isolation. In Python code, `resolve_portable_data_yaml()` already handles cross-machine paths safely.

## 5. `CHECKPOINT_MISMATCH` From `DetectionConfidenceIntelligence`
- **Symptom:** `assess()` returns `applicable=False, applicability_status="CHECKPOINT_MISMATCH"`.
- **Cause:** Intentional safety guard! New trained weights have a different `checkpoint_sha256` from `EXP-C`, so `EXP-C` isotonic calibration curves are refused rather than silently applied.
- **Fix:** Generate fresh validation calibration metrics on `val` for the new checkpoint (`scripts/evaluate_checkpoint.py`).

## 6. Windows `BrokenPipeError` / Multiprocessing Paging During Data Loading
- **Symptom:** DataLoader hangs or spikes host pagefile on Windows.
- **Fix:** Lower `--workers` from `4` to `2` or `0`, and keep `cache: false` on large mixed datasets (`lunar_mixed_v1` has `4,579` tiles).

## 7. `NotImplementedError` on `E09` / `E11` / `E12`
- **Cause:** Core Ultralytics runner supports `E00`–`E08` & `E10`. `E09` (BoulderNet Mask R-CNN Detectron2), `E11` (RF-DETR-Seg), and `E12` (WBF ensemble) require separate optional backends after Priority 1 (`E01`/`E05`) and Priority 2 (`E02`/`E04`/`E08`) finish.
