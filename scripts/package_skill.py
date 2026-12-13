#!/usr/bin/env python3
"""Validate YAML files, generate `archive-manifest.json`, and build flat `humanoiddojo-<ver>.tar.gz`."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import yaml
from yaml.nodes import MappingNode

WS_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = WS_ROOT / "skill-template"
DIST_DIR = WS_ROOT / "dist"


def _check_yaml_no_duplicate_keys(path: Path) -> None:
    root = yaml.compose(path.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
    if root is None:
        return

    def _walk(node):
        if isinstance(node, MappingNode):
            seen: set[str] = set()
            for k_node, v_node in node.value:
                key = str(k_node.value)
                if key in seen:
                    raise ValueError(f"Duplicate YAML key {key!r} in {path}")
                seen.add(key)
                _walk(v_node)
        elif hasattr(node, "value") and isinstance(node.value, list):
            for item in node.value:
                _walk(item)

    _walk(root)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    for yml in sorted(SRC_DIR.rglob("*.yaml")):
        _check_yaml_no_duplicate_keys(yml)

    skill_meta = yaml.safe_load((SRC_DIR / "skill.yaml").read_text(encoding="utf-8"))
    name = str(skill_meta["name"])
    version = str(skill_meta["version"])

    manifest_path = SRC_DIR / "archive-manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    files_entries: list[dict[str, object]] = []
    all_files: list[Path] = []
    for p in sorted(SRC_DIR.rglob("*")):
        if p.name in {".DS_Store", "__pycache__"} or p.suffix in {".pyc", ".pyo"}:
            continue
        if p.is_symlink():
            raise ValueError(f"Symlink forbidden in PAOS Skill bundle: {p}")
        if p.is_file() and p.name != "archive-manifest.json":
            rel = p.relative_to(SRC_DIR).as_posix()
            files_entries.append(
                {
                    "path": rel,
                    "sha256": _sha256(p),
                    "size": p.stat().st_size,
                }
            )
            all_files.append(p)

    manifest = {"files": files_entries, "schema_version": 1}
    manifest_path.write_text(
        json.dumps(manifest, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    all_files.append(manifest_path)

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    out_tar = DIST_DIR / f"{name}-{version}.tar.gz"

    def _flt(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = 0
        info.gid = 0
        info.uname = "root"
        info.gname = "root"
        return info

    with tarfile.open(out_tar, "w:gz", dereference=False) as tf:
        for fpath in sorted(all_files, key=lambda x: x.relative_to(SRC_DIR).as_posix()):
            rel = fpath.relative_to(SRC_DIR).as_posix()
            tf.add(fpath, arcname=rel, recursive=False, filter=_flt)

    tar_sha = _sha256(out_tar)
    (out_tar.with_suffix(".gz.sha256")).write_text(f"{tar_sha}  {out_tar.name}\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "skill": name,
                "version": version,
                "archive": str(out_tar),
                "size_bytes": out_tar.stat().st_size,
                "sha256": tar_sha,
                "file_count": len(all_files),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
