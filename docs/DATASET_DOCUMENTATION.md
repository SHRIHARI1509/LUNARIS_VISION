# Dataset Documentation — Splits, Provenance, Disagreements & Test Isolation

---

## 1. Authoritative Datasets Inside `LUNARIS-VISION`

| Dataset Directory | Provenance Scope | `train` Tiles | `val` Tiles (`shared_evaluation_v1`) | `test` Tiles | Geographic Independence |
|---|---|---|---|---|---|
| `scientific_data/prepared/lunar_manual_v1` (`EXP-A`) | Published manual only (`7` groups) | `553` (`18,295`+ instances) | `44` (`2,803` GT, `3` groups) | **PHYSICALLY EXCLUDED** | `leakage_free=true`, `0` cross-split overlaps |
| `scientific_data/prepared/lunar_mixed_v1` (`EXP-B`) | Manual + coldspots (`model_assisted`, `42` groups) | `4,579` | `44` (`2,803` GT, `3` groups) | **PHYSICALLY EXCLUDED** | `0` coldspots in `val` or `test` |
| `scientific_data/prepared/lunar_finetune_v1` (`EXP-C`/`E04`) | Stage 1 mixed + Stage 2 manual curriculum | `4,579` / `553` | `44` (`2,803` GT, `3` groups) | **PHYSICALLY EXCLUDED** | Same frozen `shared_evaluation_v1/val` |
| `scientific_data/prepared/shared_evaluation_v1` | Independently reviewed manual (`3` val groups) | `0` | `44` (`2,803` GT) | **PHYSICALLY EXCLUDED** | Frozen benchmark (`SHA-256` below) |

---

## 2. Fingerprints & Reserved Blind Test Policy

- **Original Full Evaluation Fingerprint (`val` `44` + `test` `54`, historical):** `9285211dbf30e3620b5e2aa7594d8bbf77f8e48c8859381720d17e01d063b407`
- **Isolated `LUNARIS-VISION` `val`-Only Fingerprint (`44` tiles across all 4 prepared datasets):**  
  **`3da0eccaed5be4a1e98cf361c6b2e90c113439501b75ba58f1251d745923fed7`**
- **Withheld Blind Test Groups (`54` tiles, `3,536` GT):** `moon_crater0335`, `moon_crater0472`, `moon_fresh3`.
  - These directories (`scientific_data/prepared/*/test/`) and YAML `test:` keys were removed to guarantee blind evaluation integrity.
  - Only the Lead Engineer runs final blind evaluation inside `C:\FILES\LUNARIS`.

---

## 3. Geographic Validation Groups (`val`: `44` Tiles, `2,803` GT)

- `moon_crater0031`, `moon_crater0488`, `moon_crater0559`
- GSD range across `val`: `0.6210 – 1.5559 m/px` (latitude `-53.11°` to `+52.87°`).
- Known statistical limitation: only **3 geographic groups** in `val`; avoid aggressive hyperparameter overfitting to specific crater textures.

---

## 4. Annotation Review Tracks & Open Disagreements (`Unresolved`)

Two historical review tracks are preserved untouched in `scientific_data/manifests/tracks/`:
- **`rix`/`oxo` track (`EXP-C` active export basis):** `192/192` approved (`98` eval + `94` coldspot QA). One polygon correction applied on `M104827900_0637_image` (`v2`, LF-normalized).
- **`local_idxy` track:** `153/192` approved, `39/192` rejected (`25` eval conflicts + `14` train/coldspot conflicts).
- **Status:** **`0/25` evaluation disagreements resolved** (`scientific_data/manifests/review/disagreement_queue.csv`). Do not silently alter `shared_evaluation_v1/val` labels; if creating improved/cleaned training labels on `train/`, version them separately (`v2`) with full provenance.

---

## 5. External Large Dataset Transfer (`Dist`)

Prepared images/labels are excluded from `.gitignore` to keep the Git repository lightweight. Transfer via:
```powershell
python scripts\build_data_package.py
# Distributes dist/LUNARIS_VISION_DATA_PACKAGE.zip + .sha256
# Teammate unpacks & verifies via:
powershell -ExecutionPolicy Bypass -File scripts\prepare_datasets.ps1 -DataPackageZip LUNARIS_VISION_DATA_PACKAGE.zip
```
