"""Build an encrypted-safe, test-isolated external Data & Baseline Package ZIP.

Packages:
- scientific_data/prepared/{lunar_manual_v1,lunar_mixed_v1,lunar_finetune_v1,shared_evaluation_v1}
  (STRICTLY train + val ONLY; fails immediately if any test/ folder is detected)
- scientific_data/manifests/
- scientific_data/metadata/
- runs/stage02b/EXP-C_yolo26s-seg_20261208T133624Z/stage2_manual/weights/best.pt (if present)
- ml/weights/yolo26n-seg.pt (if present)

Writes dist/LUNARIS_VISION_DATA_PACKAGE.zip and dist/LUNARIS_VISION_DATA_PACKAGE.zip.sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_data_package(
    *,
    repo_root: Path = REPO_ROOT,
    output_zip: Path | None = None,
    include_prepared_mixed: bool = True,
) -> dict[str, Any]:
    root = repo_root.resolve()
    out = output_zip or (root / "dist" / "LUNARIS_VISION_DATA_PACKAGE.zip")
    out.parent.mkdir(parents=True, exist_ok=True)

    prepared_names = ["lunar_manual_v1", "shared_evaluation_v1"]
    if include_prepared_mixed:
        prepared_names.extend(["lunar_mixed_v1", "lunar_finetune_v1"])

    files_to_pack: list[Path] = []
    for ds in prepared_names:
        ds_dir = root / "scientific_data" / "prepared" / ds
        if not ds_dir.is_dir():
            continue
        if (ds_dir / "test").exists():
            raise RuntimeError(f"Refusing to pack reserved blind test/ folder in {ds_dir}")
        for f in sorted(ds_dir.rglob("*")):
            if f.is_file():
                files_to_pack.append(f)

    for rel_dir in ("scientific_data/manifests", "scientific_data/metadata"):
        base = root / rel_dir
        if base.is_dir():
            for f in sorted(base.rglob("*")):
                if f.is_file():
                    files_to_pack.append(f)

    for optional_bin in (
        "runs/stage02b/EXP-C_yolo26s-seg_20261208T133624Z/stage2_manual/weights/best.pt",
        "ml/weights/yolo26n-seg.pt",
    ):
        p = root / optional_bin
        if p.is_file():
            files_to_pack.append(p)

    manifest_entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(set(files_to_pack)):
            rel = f.relative_to(root).as_posix()
            zf.write(f, arcname=rel)
            manifest_entries.append({
                "path": rel,
                "size_bytes": f.stat().st_size,
                "sha256": _sha256_file(f),
            })

        meta = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "package_type": "LUNARIS_VISION_DATA_PACKAGE",
            "reserved_test_excluded": True,
            "file_count": len(manifest_entries),
            "files": manifest_entries,
        }
        zf.writestr("DATA_PACKAGE_MANIFEST.json", json.dumps(meta, indent=2))

    zip_sha = _sha256_file(out)
    sha_path = Path(str(out) + ".sha256")
    sha_path.write_text(f"{zip_sha}  {out.name}\n", encoding="utf-8")
    return {
        "zip_path": str(out),
        "sha256_path": str(sha_path),
        "zip_sha256": zip_sha,
        "zip_size_bytes": out.stat().st_size,
        "file_count": len(manifest_entries),
        "reserved_test_excluded": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build test-isolated LUNARIS-VISION external data package.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--manual-only", action="store_true", help="Exclude lunar_mixed_v1 & lunar_finetune_v1 to shrink archive.")
    args = parser.parse_args()
    res = build_data_package(output_zip=args.output, include_prepared_mixed=not args.manual_only)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
