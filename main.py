#!/usr/bin/env python3
"""HumanoidDojo Main40 benchmark node (Dora, Forge 1.x).

Holds the HumanoidDojo MuJoCo 3.3.1 + GEAR-SONIC whole-body control environment,
optional Isaac Sim 5.1 RTX PathTracing camera worker, official OutcomeMonitor /
StageObserver scorer, and Forge `benchmark.controller` endpoint in one Dora node.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _core.node import run_node  # noqa: E402
from adapters.humanoiddojo_adapter import HumanoidDojoAdapter  # noqa: E402
from config import load_config  # noqa: E402


def _log(msg: str) -> None:
    print(f"[humanoiddojo_bench] {msg}", flush=True)


def main() -> int:
    config_path = os.environ.get("BENCHMARK_CONFIG", os.path.join(_HERE, "config.yaml"))
    if not os.path.isabs(config_path):
        config_path = os.path.abspath(config_path)
    cfg = load_config(config_path)
    _log(
        f"suite={cfg.suite} state_preset={cfg.state_preset} "
        f"render={cfg.render_backend}(stride={cfg.render_stride}, gpu={cfg.isaac_gpu}) "
        f"camera={cfg.camera_height}x{cfg.camera_width} channels={sorted(cfg.camera_map)}"
    )
    adapter = HumanoidDojoAdapter(cfg, log=_log)
    try:
        if getattr(cfg, "serve", False):
            from bench_tool.node import run_serve_tool  # noqa: E402

            return run_serve_tool(cfg, adapter, log=_log)
        return run_node(cfg, adapter, log=_log)
    finally:
        adapter.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
