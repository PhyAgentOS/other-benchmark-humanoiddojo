#!/usr/bin/env python3
"""Runtime verification helper for the packaged `humanoiddojo_benchmark` Node."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

REQUIRED_MODULES: tuple[str, ...] = (
    "dora",
    "forge_msgs",
    "forge_tool",
    "numpy",
    "numpy.testing",
    "numpy._core.tests",
    "pyarrow",
    "yaml",
    "mujoco",
    "onnxruntime",
    "cv2",
    "scipy",
    "zstandard",
    "PIL",
)


def check_imports() -> tuple[dict[str, str], list[str]]:
    versions: dict[str, str] = {}
    errors: list[str] = []
    for mod_name in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", None) or getattr(mod, "VERSION", None) or "ok"
            versions[mod_name] = str(ver)
        except Exception as exc:
            errors.append(f"{mod_name}: {type(exc).__name__}: {exc}")
    if versions.get("mujoco") and versions["mujoco"] != "3.3.1":
        errors.append(f"HumanoidDojo requires mujoco==3.3.1, got {versions['mujoco']}")
    return versions, errors


def check_app_and_scoring(app_dir: Path) -> list[str]:
    errors: list[str] = []
    app_str = str(app_dir.resolve())
    if app_str not in sys.path:
        sys.path.insert(0, app_str)
    for name in ("config", "result", "_core.session", "bench_tool.node", "adapters.humanoiddojo_adapter"):
        try:
            importlib.import_module(name)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    upstream = app_dir / "upstream_dojo"
    numbering = upstream / "benchmark" / "manifests" / "task-numbering.json"
    if not numbering.is_file():
        errors.append(f"Missing bundled task-numbering.json: {numbering}")
    else:
        try:
            data = json.loads(numbering.read_text(encoding="utf-8"))
            if len(data.get("public_to_runtime", {})) != 40:
                errors.append("task-numbering.json does not contain 40 Main tasks")
        except Exception as exc:
            errors.append(f"task-numbering.json parse error: {exc}")

    sources_py = upstream / "extensions" / "scoring" / "python" / "sources.py"
    if not sources_py.is_file():
        errors.append(f"Missing bundled scoring verifier: {sources_py}")
    else:
        try:
            spec = importlib.util.spec_from_file_location("_verify_hd_sources", sources_py)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.main_sources()
        except Exception as exc:
            errors.append(f"scoring source-lock verification failed: {type(exc).__name__}: {exc}")
    return errors


def check_external_assets(cache_dir_override: str | None) -> tuple[str | None, list[str]]:
    from config import resolve_cache_dir

    cache_root = Path(resolve_cache_dir(cache_dir_override))
    errors: list[str] = []
    dep_cfg = cache_root / "xr1-runtime" / "runtime" / "xr1-741" / "deployment" / "config.json"
    full40_manifest = cache_root / "full40" / "bundle" / "assets-manifest.json"
    if not full40_manifest.is_file():
        full40_manifest = cache_root / "full40" / "assets-manifest.json"
    if not dep_cfg.is_file():
        errors.append(f"Missing prepared XR1 runtime config: {dep_cfg}")
    else:
        try:
            cfg_data = json.loads(dep_cfg.read_text(encoding="utf-8"))
            sonic_root = Path(cfg_data["sonic_root"])
            found_onnx = {f.name for f in sonic_root.rglob("*.onnx")} if sonic_root.is_dir() else set()
            for onnx_name in ("model_decoder.onnx", "model_encoder.onnx"):
                if onnx_name not in found_onnx:
                    errors.append(f"Missing GEAR-SONIC ONNX controller {onnx_name} under {sonic_root}")
        except Exception as exc:
            errors.append(f"Invalid XR1 deployment config {dep_cfg}: {exc}")
    if not full40_manifest.is_file():
        errors.append(f"Missing assembled full40 assets-manifest.json under {cache_root / 'full40'}")
    return str(cache_root), errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-dir", type=Path, default=Path(__file__).resolve().parents[1] / "app")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--isaac-python", type=str, default=None)
    parser.add_argument("--require-assets", action="store_true")
    parser.add_argument("--require-isaac", action="store_true")
    args = parser.parse_args()

    versions, import_errors = check_imports()
    app_errors = check_app_and_scoring(args.app_dir) if args.app_dir.is_dir() else [f"missing app_dir: {args.app_dir}"]

    cache_path: str | None = None
    asset_errors: list[str] = []
    isaac_py: str | None = None
    isaac_errors: list[str] = []

    if not app_errors:
        from config import resolve_isaac_python

        cache_path, found_asset_errors = check_external_assets(args.cache_dir)
        if args.require_assets:
            asset_errors = found_asset_errors
        isaac_py = resolve_isaac_python(args.isaac_python, args.cache_dir)
        if args.require_isaac and not isaac_py:
            isaac_errors.append(
                "Isaac Sim 5.1 Python 3.11 interpreter not found (set HUMANOIDDOJO_ISAAC_PYTHON or prepare isaac-env)"
            )

    errors: list[str] = []
    if sys.version_info[:2] != (3, 12):
        errors.append(f"expected Python 3.12, got {sys.version.split()[0]}")
    errors.extend(import_errors)
    errors.extend(app_errors)
    errors.extend(asset_errors)
    errors.extend(isaac_errors)

    report = {
        "ok": not errors,
        "python": sys.version.split()[0],
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "cache_dir": cache_path,
        "assets_ready": not found_asset_errors if not app_errors else False,
        "isaac_python": isaac_py,
        "modules": versions,
        "errors": errors,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
