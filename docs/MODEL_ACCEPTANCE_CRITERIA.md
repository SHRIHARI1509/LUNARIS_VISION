# Model Acceptance Criteria & Gate `G1` (`TECHNICAL_LOCK.md` §3)

---

## 1. Engineering Targets Required to Clear Gate `G1`

Per `docs/TECHNICAL_LOCK.md` §3 and `docs/handover/INDEPENDENT_EVALUATION_PROTOCOL.md`, a winning candidate replaces `EXP-C` and advances toward `G1_PASSED` only when evaluated under identical validation methodology:

1. **Detection Recall & Precision Operating Point (Primary Target):**
   - Engineering target: **`>= 90%` recall for resolvable mission-critical boulders** at an operating confidence threshold achieving **`>= 70%` precision** on shared `val`.
   - If the target is missed in specific pixel bands (e.g., `<= 5 px`), report exact band failures rather than averaging over large rocks; Stage 03D will restrict supported minimum detectable size accordingly.
2. **Mandatory Architectural Comparison Completed:**
   - Primary **`YOLO26s-seg`** (`E01` / `E02` / `E04`) compared side-by-side against locked **`YOLO11s-seg`** comparator (`E05`) on identical `shared_evaluation_v1/val` data and budget.
3. **Segmentation & Sizing Accuracy:**
   - Vector Mask `AP50` and Equivalent-Diameter MAE/Bias reported in metres (`ml/evaluation/metrics.py`), improving upon `EXP-C` (`Mask AP50=0.5153` `quick_scan` / `0.5505` `precision_scan`, `Eq-Diam MAE=0.6510 m`).
4. **Confidence Calibration Verified:**
   - Out-of-fold Leave-One-Group-Out calibration reduces ECE cleanly vs raw confidence (`EXP-C` benchmark: `0.0204` box / `0.0224` mask Isotonic ECE on `quick_scan`).
5. **Deduplication & Runtime Constraints:**
   - `regional_scan` and `precision_scan` overlapping-tile duplicate rates documented on `val`; inference runs smoothly at `max_det=1000` without CPU/GPU timeouts.
6. **External Blind Evaluation Caveat (Formal `G1` Final Sign-Off):**
   - Because `shared_evaluation_v1/test` was evaluated once on `EXP-C` (`3` geo groups) and `val` also has `3` geo groups, formal `G1` certification in the lead repo additionally requires an independent non-overlapping held-out test check.

---

## 2. Abstention Rules (`Zero Fabricated Capability`)
- If `1–3 px` GT instances remain absent or unvalidated (`0` GT), detectability in `1–3 px` stays **`null` (`UNESTABLISHED`)** — do not claim sub-`5 px` detection capability without empirical validation counts (`n >= 30` minimum per band target).
- Keep `scientifically_optimized = False` inside inference profiles until the Lead Engineer promotes a `G1`-verified checkpoint.
