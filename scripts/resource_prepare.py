#!/usr/bin/env python3
"""Download, SHA-256 verify, and assemble HumanoidDojo external runtime assets.

Populates `~/.PhyAgentOS/cache/humanoiddojo` (or `--cache-dir`) with:
  1. `downloads/sonic/model_{decoder,encoder}.onnx` (from `nvidia/GEAR-SONIC`)
  2. `downloads/xr1/xr1-h01-741-v1-assets.tar.gz` -> `xr1-runtime/`
  3. `downloads/scenes/full40-render-control-assets.tar.gz` -> `full40/`
  4. Optional pre-extracted task scenes under `prepared_scenes/` (`--tasks H01`)
  5. Optional isolated Isaac Sim 5.1 Python 3.11 venv under `isaac-env/` (`--isaac-base-python`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = APP_ROOT / "upstream_dojo"

SONIC_ARTIFACTS: tuple[dict[str, object], ...] = (
    {
        "filename": "model_decoder.onnx",
        "repo": "nvidia/GEAR-SONIC",
        "path": "model_decoder.onnx",
        "bytes": 40_900_688,
        "sha256": "c7241a12dc9bb935a4b898c6f89f00f4b8fc0308c973e8e441487a1cb13b311d",
    },
    {
        "filename": "model_encoder.onnx",
        "repo": "nvidia/GEAR-SONIC",
        "path": "model_encoder.onnx",
        "bytes": 50_100_513,
        "sha256": "013ab028c980147f929b4d9081b76f3d0ba6a7f6c9f6da7c6a921b1846df124b",
    },
)

SCENE_ARCHIVES: tuple[dict[str, object], ...] = (
    {
        "subdir": "xr1",
        "filename": "xr1-h01-741-v1-assets.tar.gz",
        "repo": "HumanoidLab/HumanoidDojo-Scenes",
        "repo_type": "dataset",
        "revision": "f6916967a7e07323915a7445bb669aa41fd1bd28",
        "bytes": 675_573_728,
        "sha256": "e414d757054957e8a9fcbf740f7343c01e4a52e0109d7bb97524bf5aa670e3eb",
    },
    {
        "subdir": "scenes",
        "filename": "full40-render-control-assets.tar.gz",
        "repo": "HumanoidLab/HumanoidDojo-Scenes",
        "repo_type": "dataset",
        "revision": "f6916967a7e07323915a7445bb669aa41fd1bd28",
        "bytes": 2_787_447_467,
        "sha256": "c09f5cde24d0b25d277cbef2ac0096dc1ab9202e35e8edabae32b64cf468a919",
    },
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verified(path: Path, expected_bytes: int, expected_sha: str) -> bool:
    return path.is_file() and path.stat().st_size == expected_bytes and _sha256(path) == expected_sha


def _download(url: str, dest: Path, expected_bytes: int, expected_sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _verified(dest, expected_bytes, expected_sha):
        return
    print(f"[resource_prepare] downloading {url} -> {dest}", file=sys.stderr)
    subprocess.run(
        ["curl", "-fL", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", str(dest), url],
        check=True,
    )
    if not _verified(dest, expected_bytes, expected_sha):
        actual_sz = dest.stat().st_size if dest.exists() else -1
        actual_sha = _sha256(dest) if dest.exists() else "missing"
        raise RuntimeError(
            f"Checksum/size mismatch for {dest}: expected ({expected_bytes}, {expected_sha}), "
            f"got ({actual_sz}, {actual_sha})"
        )


def _hf_url(endpoint: str, repo: str, filename: str, *, repo_type: str = "model", revision: str = "main") -> str:
    base = endpoint.rstrip("/")
    prefix = f"{base}/datasets/{repo}" if repo_type == "dataset" else f"{base}/{repo}"
    return f"{prefix}/resolve/{revision}/{filename}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "HUMANOIDDOJO_CACHE_DIR",
                str(Path.home() / ".PhyAgentOS" / "cache" / "humanoiddojo"),
            )
        ),
    )
    parser.add_argument(
        "--hf-endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        help="Hugging Face endpoint (e.g. https://huggingface.co or https://hf-mirror.com)",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=["H01"],
        help="Public task IDs to pre-extract into prepared_scenes/ (pass empty to skip)",
    )
    parser.add_argument(
        "--isaac-base-python",
        type=Path,
        default=None,
        help="Optional Isaac Sim 5.1 Python 3.11 interpreter used to create isolated isaac-env/",
    )
    args = parser.parse_args()

    cache_dir = args.cache_dir.expanduser().resolve()
    dl_dir = cache_dir / "downloads"
    sonic_dir = dl_dir / "sonic"

    for item in SONIC_ARTIFACTS:
        url = _hf_url(
            args.hf_endpoint,
            str(item["repo"]),
            str(item["path"]),
            repo_type="model",
            revision="main",
        )
        _download(url, sonic_dir / str(item["filename"]), int(item["bytes"]), str(item["sha256"]))

    archive_paths: dict[str, Path] = {}
    for item in SCENE_ARCHIVES:
        dest = dl_dir / str(item["subdir"]) / str(item["filename"])
        url = _hf_url(
            args.hf_endpoint,
            str(item["repo"]),
            str(item["filename"]),
            repo_type=str(item["repo_type"]),
            revision=str(item["revision"]),
        )
        _download(url, dest, int(item["bytes"]), str(item["sha256"]))
        archive_paths[str(item["subdir"])] = dest

    xr1_runtime = cache_dir / "xr1-runtime"
    xr1_cfg = xr1_runtime / "runtime" / "xr1-741" / "deployment" / "config.json"
    if not xr1_cfg.is_file():
        subprocess.run(
            [
                sys.executable,
                str(UPSTREAM_ROOT / "portable" / "xr1_h01" / "install.py"),
                "--target",
                str(xr1_runtime),
                "--scene-archive",
                str(archive_paths["xr1"]),
                "--controllers",
                str(sonic_dir),
            ],
            check=True,
        )

    full40_root = cache_dir / "full40"
    full40_bundle = full40_root / "bundle"
    if not (full40_bundle / "assets-manifest.json").is_file():
        subprocess.run(
            [
                sys.executable,
                str(UPSTREAM_ROOT / "tools" / "assemble_scene_bundle.py"),
                "--bundle",
                "full40-render-control",
                "--assets-archive",
                str(archive_paths["scenes"]),
                "--output",
                str(full40_root),
            ],
            check=True,
        )

    prepared_ws = cache_dir / "prepared_scenes"
    if args.tasks:
        eval_dir = str(UPSTREAM_ROOT / "portable" / "evaluation")
        if eval_dir not in sys.path:
            sys.path.insert(0, eval_dir)
        from prepare import prepare as prepare_scenes  # type: ignore

        prepare_scenes(
            {
                "scene_bundle": str(full40_bundle),
                "workspace": str(prepared_ws),
                "reference_runtime": str(xr1_runtime),
            },
            list(args.tasks),
        )

    isaac_python_out: str | None = None
    if args.isaac_base_python is not None:
        base_py = args.isaac_base_python.expanduser().resolve()
        isaac_env = cache_dir / "isaac-env"
        if not (isaac_env / "bin" / "python").is_file():
            subprocess.run(
                [str(base_py), "-m", "venv", "--system-site-packages", str(isaac_env)],
                check=True,
            )
            subprocess.run(
                [
                    str(isaac_env / "bin" / "python"),
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "mujoco==3.3.1",
                ],
                check=False,
            )
        isaac_python_out = str(isaac_env / "bin" / "python")

    receipt = {
        "ok": True,
        "cache_dir": str(cache_dir),
        "xr1_runtime": str(xr1_runtime),
        "full40_bundle": str(full40_bundle),
        "prepared_scenes": str(prepared_ws),
        "prepared_tasks": list(args.tasks),
        "isaac_python": isaac_python_out,
    }
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
