"""Launch HumanoidDojo Isaac Sim 5.1 renderer with single-GPU isolation support.

Extends upstream `portable/evaluation/renderer_worker.py` with:
1. `--physics-gpu` forwarding so `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu>`
   isolates CUDA context creation to a single GPU (`physics_gpu=0`) without triggering
   multi-GPU IOMMU P2P bandwidth probes, while `--gpu` selects the matching Vulkan RTX device.
2. Dynamic `assets-manifest.json` reload when new tasks are prepared on demand across sessions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()

    request = json.loads(args.request.read_text(encoding="utf-8"))
    service = Path(request["service_dir"])
    original = service / "figure_renderer_optimized.py"
    source = original.read_text(encoding="utf-8")

    needle = "                if key.endswith('cfgFilePath') and not Path(value).is_file():"
    if source.count(needle) != 1:
        raise ValueError("Unsupported reference renderer profile loader")
    source = source.replace(
        needle,
        "                if key.endswith('cfgFilePath') and not Path(value).is_absolute():\n"
        "                    value = str((ROOT / value).resolve())\n" + needle,
    )

    for old, new in (
        ("str(ROOT/'cache/isaac')", "str(args.output/'cache/isaac')"),
        ("str(ROOT/'cache/isaac-data')", "str(args.output/'cache/isaac-data')"),
    ):
        if source.count(old) != 1:
            raise ValueError("Unsupported reference renderer cache loader")
        source = source.replace(old, new)

    assets_needle = "        required=set(assets[task]['task']['objects']);covered=set();bindings=[]"
    if source.count(assets_needle) == 1:
        source = source.replace(
            assets_needle,
            "        if task not in assets:\n"
            "            assets.update(json.loads(args.assets_manifest.read_text())['tasks'])\n"
            + assets_needle,
        )

    module = types.ModuleType("evaluation_original_renderer")
    module.__file__ = str(original)
    sys.path[:0] = [str(service), str(request["batch_dir"])]
    exec(compile(source, str(original), "exec"), module.__dict__)
    module.ROOT = Path(request["scene_bundle"])

    output = Path(request["renderer_output"])
    output.mkdir(parents=True, exist_ok=True)
    overlay_meta = {
        "source": str(original),
        "source_sha256": _sha256(original),
        "changes": [
            "full40 resource root",
            "absolute color-management profile resolution",
            "per-run cache paths",
            "on-demand assets-manifest reload",
            "explicit physics_gpu forwarding",
        ],
        "physics_changed": False,
        "scene_assets_changed": False,
    }
    (output / "overlay.json").write_text(json.dumps(overlay_meta, indent=2) + "\n", encoding="utf-8")

    argv = [
        str(original),
        "--socket",
        str(request["render_socket"]),
        "--output",
        str(output),
        "--gpu",
        str(request["gpu"]),
        "--batch-dir",
        str(request["batch_dir"]),
        "--assets-manifest",
        str(request["assets_manifest"]),
    ]
    if request.get("physics_gpu") is not None:
        argv.extend(["--physics-gpu", str(request["physics_gpu"])])
    sys.argv = argv
    module.main()


if __name__ == "__main__":
    main()
