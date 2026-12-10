# Model Delivery & Application Substitution Contract

---

## 1. Checkpoint-Agnostic Application Interface (`LunarBoulderDetector`)
The production LUNARIS backend, Unified Science Engine, and Mission Navigator interact strictly with **`ml/inference/engine.py`** (`LunarBoulderDetector`):
- Loads any Ultralytics YOLO segmentation checkpoint (`YOLO(ckpt_path, task="segment")`), automatically raising `Segment26` / head `max_det` to `1000` via `apply_head_max_det`.
- Exposes standardized dictionary outputs per detection (`bbox`, `polygon`, `confidence`, `area_px`, `equiv_diameter_px`, `feret_diameter_px`, `equiv_diameter_m`, `feret_diameter_m`, `profile`, `checkpoint_sha256`).
- Therefore, **improved YOLO26s-seg / YOLO11s-seg / YOLO26m-seg / YOLO26s-seg-P2 weights drop directly into LUNARIS without rewriting downstream Stage 03–07 modules.**
- Stage 03D calibration & detectability registries (`ml/evaluation/confidence.py`, `detectability.py`) hash-bind strictly to `checkpoint_sha256` (`CHECKPOINT_MISMATCH` guard prevents stale calibrators).

---

## 2. Required 16-File Model Delivery Package (`Task 09`)

Whenever you finish training a winning experiment (e.g., `E01`, `E02`, `E04`, `E05`, `E08`), run:
```powershell
python scripts\evaluate_checkpoint.py --weights <RUN_DIR>\weights\best.pt --profile quick_scan --device 0 --output-dir <RUN_DIR>
python scripts\package_model_delivery.py --run-dir <RUN_DIR> --exp <EXP_ID> --out dist\<EXP_ID>_delivery
```
This creates `<EXP_ID>_delivery/` and `<EXP_ID>_delivery.zip` containing all required artifacts:
1. `best.pt` — Selected best checkpoint (`weights/best.pt`)
2. `last.pt` — Final epoch checkpoint (or `last.pt.missing.txt` if pruned)
3. `config.yaml` — Exact resolved training arguments (`resolved_config.yaml` / `args.yaml`)
4. `experiment_metadata.json` — Experiment ID, seed, epoch counts, SHA-256, `reserved_test_evaluated=false`
5. `dataset_fingerprint.json` — Frozen `val` SHA-256 (`3da0eccaed5be4a1e98cf361c6b2e90c113439501b75ba58f1251d745923fed7`)
6. `validation_metrics.json` — Full vector + box precision, recall, F1, size-band recall (`val`)
7. `confusion_matrix.png` — Confusion matrix plot
8. `pr_curve.png` — Precision-Recall curve plot
9. `f1_curve.png` — F1-confidence curve plot
10. `calibration_report.json` — ECE & Brier reliability output on `val`
11. `detectability_report.json` — Pixel & metre size-band recall / Wilson interval summary
12. `latency_benchmark.json` — Mean/P95 latency, peak VRAM (MB), duplicate rate
13. `environment_provenance.json` — Exact GPU model, CUDA/PyTorch/Ultralytics versions, Python spec
14. `model_card.md` — Concise candidate card & operating limits
15. `artifact_manifest.json` — Structured JSON inventory with byte sizes & SHA-256 hashes
16. `checksums.sha256` — Standard `sha256sum`-verifiable seal across every packaged artifact

---

## 3. Handoff to Lead Repo (`C:\FILES\LUNARIS`)
1. Send `<EXP_ID>_delivery.zip` + `checksums.sha256` to the Project Lead (do NOT push large `.pt` binaries to Git).
2. Lead verifies checksums, runs single-use blind evaluation if nominated for `G1`, updates calibration/detectability registries for the new `checkpoint_sha256`, and substitutes the checkpoint path in `LUNARIS`.
