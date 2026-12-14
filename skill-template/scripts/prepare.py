#!/usr/bin/env python3
"""Stdlib-only preparation helper for the PAOS `humanoiddojo` Skill.

Prepares:
1. HumanoidDojo Main40 simulation scenes + NVIDIA GEAR-SONIC ONNX controllers via
   `${FORGE_RUNTIME_BIN}/humanoiddojo_benchmark --prepare-resources` (if not cached).
2. Official `HumanoidLab/apartment_pi05` (`pi05_apartment_v3_20261130.tar.gz`,
   SHA-256 `32ec6368a4ec5d187789bc2c6d711ba8bd9c3b4368bae102f0e68a0259a297cf`),
   extracted and converted once via `scripts/convert_humanoiddojo_pi05.py` into
   `~/.PhyAgentOS/weights/humanoiddojo/pi05_apartment_v3_lerobot`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")

PI05_REPO_ID = "HumanoidLab/apartment_pi05"
PI05_REVISION = "047f83c73c0b78d55653c659ad1ccf1667a54d93"
PI05_ARCHIVE = "pi05_apartment_v3_20261130.tar.gz"
PI05_BYTES = 12_440_912_918
PI05_SHA256 = "32ec6368a4ec5d187789bc2c6d711ba8bd9c3b4368bae102f0e68a0259a297cf"

TOKENIZER_REPO_ID = "google/paligemma-3b-pt-224"
TOKENIZER_REVISION = "35e4f46485b4d07967e7e9935bc3786aad50687c"
TOKENIZER_FILES = (
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)


def log(msg: str) -> None:
    print(f"[humanoiddojo-prepare] {msg}", flush=True)


def hf_token() -> str | None:
    for k in TOKEN_VARS:
        v = os.environ.get(k, "").strip()
        if v:
            return v
    return None


def weights_root() -> Path:
    raw = os.environ.get("HUMANOIDDOJO_WEIGHTS_DIR") or "~/.PhyAgentOS/weights/humanoiddojo"
    return Path(os.path.expandvars(raw)).expanduser().resolve()


def cache_root() -> Path:
    raw = os.environ.get("HUMANOIDDOJO_CACHE_DIR") or "~/.PhyAgentOS/cache/humanoiddojo"
    return Path(os.path.expandvars(raw)).expanduser().resolve()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _curl_download(url: str, dst: Path, expected_bytes: int | None = None, use_token: bool = False) -> None:
    if dst.is_file() and (expected_bytes is None or dst.stat().st_size == expected_bytes):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    cmd = [
        "curl", "-fSL", "--retry", "5", "--retry-delay", "3",
        "--connect-timeout", "30", "-C", "-", "-o", str(part),
    ]
    tok = hf_token() if use_token else None
    if tok:
        cmd += ["-H", f"Authorization: Bearer {tok}"]
    cmd.append(url)
    subprocess.run(cmd, check=True)
    if expected_bytes is not None and part.stat().st_size != expected_bytes:
        raise RuntimeError(f"Size mismatch for {dst}: got {part.stat().st_size}, expected {expected_bytes}")
    os.replace(part, dst)


def prepare_sim_resources() -> None:
    croot = cache_root()
    dep_cfg = croot / "xr1-runtime" / "runtime" / "xr1-741" / "deployment" / "config.json"
    full40_manifest = croot / "full40" / "bundle" / "assets-manifest.json"
    if dep_cfg.is_file() and full40_manifest.is_file():
        log(f"HUMANOIDDOJO_SIM_CACHED: {croot}")
        return
    runtime_bin = os.environ.get("FORGE_RUNTIME_BIN", "").strip()
    bench_bin = Path(runtime_bin) / "humanoiddojo_benchmark" if runtime_bin else None
    if bench_bin and bench_bin.is_file():
        log(f"Preparing simulation resources via {bench_bin} --prepare-resources...")
        subprocess.run(
            [str(bench_bin), "--prepare-resources", "--cache-dir", str(croot), "--hf-endpoint", HF_ENDPOINT],
            check=True,
        )
    else:
        raise FileNotFoundError(
            f"Simulation assets not prepared at {croot} and FORGE_RUNTIME_BIN/humanoiddojo_benchmark not set."
        )


def ensure_tokenizer(wroot: Path) -> Path:
    tok_dir = wroot / "paligemma_3b_pt_224_tokenizer"
    if all((tok_dir / f).is_file() for f in TOKENIZER_FILES):
        return tok_dir

    # Reuse any existing local PaliGemma tokenizer copy on the host (e.g. robodojo/vlabench cache)
    local_candidates = [
        Path(os.environ.get("HUMANOIDDOJO_TOKENIZER_DIR", "")) if os.environ.get("HUMANOIDDOJO_TOKENIZER_DIR") else None,
        wroot.parent / "robodojo" / "paligemma_3b_pt_224_tokenizer",
        wroot.parent / "vlabench" / "paligemma_3b_pt_224_tokenizer",
    ]
    for cand in local_candidates:
        if cand and cand.is_dir() and all((cand / f).is_file() for f in TOKENIZER_FILES):
            tok_dir.mkdir(parents=True, exist_ok=True)
            for f in TOKENIZER_FILES:
                shutil.copy2(cand / f, tok_dir / f)
            log(f"Copied local PaliGemma tokenizer from {cand} -> {tok_dir}")
            return tok_dir

    tok_dir.mkdir(parents=True, exist_ok=True)
    for fname in TOKENIZER_FILES:
        url = f"{HF_ENDPOINT}/{TOKENIZER_REPO_ID}/resolve/{TOKENIZER_REVISION}/{fname}"
        _curl_download(url, tok_dir / fname, expected_bytes=None, use_token=True)
    return tok_dir


def find_converter_python() -> str:
    candidates = [
        os.environ.get("HUMANOIDDOJO_CONVERT_PYTHON", "").strip(),
        str(Path.home() / "miniconda3" / "envs" / "convert" / "bin" / "python"),
        str(Path.home() / "miniconda3" / "envs" / "pi05" / "bin" / "python"),
        sys.executable,
    ]
    for py in candidates:
        if py and Path(py).is_file():
            res = subprocess.run(
                [py, "-c", "import jax, orbax.checkpoint, torch, safetensors"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                return py
    raise RuntimeError(
        "Converting OpenPI Orbax checkpoint requires a Python environment with "
        "`jax`, `orbax-checkpoint`, `torch`, and `safetensors` (set HUMANOIDDOJO_CONVERT_PYTHON)."
    )


def prepare_pi05(skill_root: Path, wroot: Path) -> None:
    out_dir = wroot / "pi05_apartment_v3_lerobot"
    required = (
        "model.safetensors",
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "tokenizer.json",
    )
    if all((out_dir / f).is_file() for f in required):
        log(f"HUMANOIDDOJO_PI05_CACHED: {out_dir}")
        return

    tok_dir = ensure_tokenizer(wroot)
    raw_dir = wroot / "pi05_apartment_raw"
    orbax_ckpts = sorted(raw_dir.rglob("checkpoints/40000")) if raw_dir.is_dir() else []

    if not orbax_ckpts:
        archive = wroot / "downloads" / PI05_ARCHIVE
        url = f"{HF_ENDPOINT}/{PI05_REPO_ID}/resolve/{PI05_REVISION}/{PI05_ARCHIVE}"
        log(f"Downloading {PI05_REPO_ID}@{PI05_REVISION[:12]}/{PI05_ARCHIVE} -> {archive}")
        _curl_download(url, archive, expected_bytes=PI05_BYTES, use_token=False)
        actual_sha = _sha256(archive)
        if actual_sha != PI05_SHA256:
            raise RuntimeError(f"SHA-256 mismatch for {archive}: {actual_sha} != {PI05_SHA256}")
        raw_dir.mkdir(parents=True, exist_ok=True)
        if shutil.which("pigz"):
            subprocess.run(["tar", "-I", "pigz", "-xf", str(archive), "-C", str(raw_dir)], check=True)
        else:
            subprocess.run(["tar", "-xzf", str(archive), "-C", str(raw_dir)], check=True)
        orbax_ckpts = sorted(raw_dir.rglob("checkpoints/40000"))
        if not orbax_ckpts:
            raise FileNotFoundError(f"checkpoints/40000 not found after extracting {archive}")

    conv_py = find_converter_python()
    converter = skill_root / "scripts" / "convert_humanoiddojo_pi05.py"
    log(f"Converting Orbax checkpoint {orbax_ckpts[0]} -> {out_dir} via {conv_py}...")
    subprocess.run(
        [
            conv_py,
            "-s",
            "-B",
            str(converter),
            "--orbax-dir",
            str(orbax_ckpts[0]),
            "--dst",
            str(out_dir),
            "--tokenizer",
            str(tok_dir),
        ],
        check=True,
    )
    log(f"HUMANOIDDOJO_WEIGHTS_READY: profile=pi05 ckpt={out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skill-root", type=Path, required=True)
    ap.add_argument("--profile", default="pi05", choices=("pi05",))
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--skip-weights", action="store_true")
    args = ap.parse_args()

    skill_root = args.skill_root.expanduser().resolve()
    if not args.skip_sim:
        prepare_sim_resources()

    if not args.skip_weights:
        wroot = weights_root()
        wroot.mkdir(parents=True, exist_ok=True)
        if args.profile == "pi05":
            prepare_pi05(skill_root, wroot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
