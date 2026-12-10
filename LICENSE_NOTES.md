# LUNARIS-VISION — Licensing & Attribution Notes

## 1. Software & Model Framework Licensing
- **Ultralytics (`ultralytics==8.4.226`, YOLO26s-seg / YOLO11s-seg):** Governed by **AGPL-3.0** unless an alternative commercial Ultralytics license is obtained by the team. LUNARIS-VISION strictly follows the AGPL-3.0 open-source compliance path documented in `docs/TECHNICAL_LOCK.md` §8 and `ml/training/model_registry.py`.
- **PyTorch / TorchVision:** BSD-3-Clause License (CUDA 12.8 runtime components governed by NVIDIA EULA / CUDA redistributable terms).
- **SAHI / Shapely / NumPy / SciPy / Scikit-Learn / Scikit-Image / OpenCV:** OSI-approved BSD / MIT / Apache-2.0 licenses.

## 2. Dataset & Scientific Imagery Attribution
- **BOULDERING 2024 Processed (`Zenodo 14250874`) & Raw (`Zenodo 14250970`):** CC-BY-4.0 (`scientific_data/metadata/sources.json`). Note cold-spot subset provenance is mixed (`model_assisted`, excluded from validation/test splits).
- **NASA LROC NAC PDS RDR (`NAC_DTM_APOLLO17_2M` metadata reference):** NASA Planetary Data System public domain; cite Arizona State University / NASA LROC Science Operations Center.
- **Reserved Blind Test Data:** Held-out `shared_evaluation_v1/test` tiles (`moon_crater0335`, `moon_crater0472`, `moon_fresh3`) are omitted from this repository and remain managed in the lead `LUNARIS` repository for single-use blind evaluation.
