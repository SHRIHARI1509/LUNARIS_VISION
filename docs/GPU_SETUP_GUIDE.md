# GPU Setup Guide (Windows · NVIDIA RTX 5070 Laptop GPU 8 GB VRAM)

---

## 1. Verified Target Hardware & Software Baseline

- **OS:** Windows 10/11 AMD64
- **Python:** `3.11.9` (`3.11.x` recommended)
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (`8,123–8,151 MiB` VRAM, Blackwell `sm_120`)
- **CUDA Runtime Stack:** `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`
- **Perception Framework:** `ultralytics==8.4.226`, `sahi>=0.11.18`, `shapely>=2.0.6`, `opencv-python`

---

## 2. Clean Workstation Setup Steps

```powershell
# 1. Clone LUNARIS-VISION (private repo)
git clone <PRIVATE_GITHUB_URL> C:\FILES\LUNARIS-VISION
cd C:\FILES\LUNARIS-VISION

# 2. Build isolated CUDA 12.8 virtual environment (.venv-gpu)
powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_env.ps1
.\.venv-gpu\Scripts\Activate.ps1

# 3. Verify GPU, CUDA sm_120, packages, and YOLO26s-seg / YOLO11s-seg architecture configs
python scripts\verify_gpu_stack.py --require-cuda

# 4. Unpack external test-isolated data package (distributed separately via SHA-256 zip)
powershell -ExecutionPolicy Bypass -File scripts\prepare_datasets.ps1 -DataPackageZip <PATH_TO_ZIP>

# 5. Verify self-containment, dataset test-split isolation, and unit tests
python scripts\verify_self_contained.py
pytest tests/ -q
```

---

## 3. RTX 5070 8 GB VRAM Training Guidelines

- **AMP / Mixed Precision:** Keep `amp: true` (default in `training_baseline.yaml`).
- **Batch Size by Resolution:**
  - `imgsz=640`, `mask_ratio=2` (`E01`, `E03`, `E04`, `E05`): `--batch 4` (or `--batch 8` if VRAM < 6.5 GB peak; `_train_with_oom_backoff` automatically halves batch down to `2` on CUDA OOM).
  - `imgsz=1024`, `mask_ratio=1` (`E02`) or `YOLO26m-seg` (`E08`) or `P2` head (`E10`): `--batch 2` recommended.
- **Dense Evaluation Safety (`max_det`):** Keep `max_det=1000` (tiles reach `~709` GT instances).
- **Windows DataLoader Workers:** Use `--workers 4` (or `--workers 2` if shared memory paging occurs on `16 GB` host RAM).
