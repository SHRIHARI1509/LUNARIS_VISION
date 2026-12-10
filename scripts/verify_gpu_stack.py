"""Verify GPU, CUDA, PyTorch, Ultralytics, and RTX 5070 8 GB VRAM compatibility."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def collect_stack_report(*, require_cuda: bool = False) -> dict[str, Any]:
    """Inspect installed packages, CUDA devices, and YOLO26s-seg / YOLO11s-seg readiness."""
    from ml.training.colab_preflight import REQUIRED_PACKAGES
    from ml.training.model_registry import check_ultralytics_compatibility
    from ml.utils.env import collect_hardware_report

    hw = collect_hardware_report(REPO_ROOT)
    pkg_versions = hw.get("ml_packages", {})
    missing_pkgs = [p for p in REQUIRED_PACKAGES if not pkg_versions.get(p)]

    model_checks = {}
    for arch in ("yolo26s-seg", "yolo11s-seg"):
        try:
            model_checks[arch] = check_ultralytics_compatibility(arch)
        except Exception as exc:
            model_checks[arch] = {"compatible": False, "error": str(exc)}

    cuda_ok = bool(hw.get("gpu", {}).get("cuda_gpu_available", False))
    passed = (len(missing_pkgs) == 0) and (cuda_ok or not require_cuda) and all(
        v.get("compatible", False) for v in model_checks.values()
    )

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "hardware": hw,
        "missing_packages": missing_pkgs,
        "model_architecture_checks": model_checks,
        "cuda_required": require_cuda,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify LUNARIS-VISION GPU/ML software stack.")
    parser.add_argument("--require-cuda", action="store_true", help="Exit non-zero if CUDA GPU is unavailable.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    report = collect_stack_report(require_cuda=args.require_cuda)
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt, encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
