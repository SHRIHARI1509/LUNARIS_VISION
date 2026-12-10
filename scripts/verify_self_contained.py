"""Self-containment, test-set isolation, leakage, and secret check for LUNARIS-VISION."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


FORBIDDEN_IMPORTS = {"science", "backend", "frontend"}
SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)


def run_self_containment_checks(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    root = repo_root.resolve()
    import_violations: list[dict[str, str]] = []
    source_path_leaks: list[dict[str, str]] = []
    secret_hits: list[dict[str, str]] = []

    for sub in ("ml", "scripts", "tests"):
        base = root / sub
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root).as_posix()
            if p.suffix == ".py":
                txt = p.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(txt, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            if top in FORBIDDEN_IMPORTS:
                                import_violations.append({"file": rel, "import": alias.name})
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".")[0]
                        if top in FORBIDDEN_IMPORTS:
                            import_violations.append({"file": rel, "import": node.module})
                if p.name != "verify_self_contained.py" and (
                    "C:\\FILES\\LUNARIS\\" in txt or "C:/FILES/LUNARIS/" in txt or "C:\\FILES\\LUNARIS\"" in txt
                ):
                    source_path_leaks.append({"file": rel, "match": "C:\\FILES\\LUNARIS reference"})
                for pat in SECRET_PATTERNS:
                    if pat.search(txt):
                        secret_hits.append({"file": rel, "pattern": pat.pattern})

    # Verify prepared datasets omit all test/ folders & test: keys
    test_dirs_found: list[str] = []
    data_yaml_test_keys: list[str] = []
    prep_dir = root / "scientific_data" / "prepared"
    if prep_dir.is_dir():
        for ds in prep_dir.iterdir():
            if not ds.is_dir():
                continue
            if (ds / "test").exists():
                test_dirs_found.append(ds.relative_to(root).as_posix() + "/test")
            dy = ds / "data.yaml"
            if dy.is_file() and '"test"' in dy.read_text(encoding="utf-8"):
                data_yaml_test_keys.append(dy.relative_to(root).as_posix())

    # Verify package imports resolve strictly inside REPO_ROOT
    import ml
    ml_origin = Path(ml.__file__).resolve()
    imported_inside_root = ml_origin.is_relative_to(root)

    passed = (
        not import_violations
        and not source_path_leaks
        and not secret_hits
        and not test_dirs_found
        and not data_yaml_test_keys
        and imported_inside_root
    )
    return {
        "repo_root": str(root),
        "ml_module_origin": str(ml_origin),
        "imported_inside_root": imported_inside_root,
        "import_violations": import_violations,
        "source_path_leaks": source_path_leaks,
        "secret_hits": secret_hits,
        "test_dirs_found": test_dirs_found,
        "data_yaml_test_keys": data_yaml_test_keys,
        "passed": passed,
    }


def main() -> int:
    res = run_self_containment_checks()
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
