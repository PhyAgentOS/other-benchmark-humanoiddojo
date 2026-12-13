"""HumanoidDojo Main40 benchmark node configuration (Forge 1.x).

Shared scheduling fields come from `_core.config.BaseBenchmarkConfig`;
HumanoidDojo-specific suites, 46-D proprioceptive state names, 78-D GEAR-SONIC
action contract, camera routing, and external cache/renderer path resolution
live here.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import yaml


def _import_core(name: str):
    """Import `_core.<name>` without keeping parent directory on sys.path."""
    import importlib

    try:
        return importlib.import_module("_core." + name)
    except ImportError:
        p = str(Path(__file__).resolve().parents[1])
        sys.path.insert(0, p)
        try:
            return importlib.import_module("_core." + name)
        finally:
            if p in sys.path:
                sys.path.remove(p)


_m = _import_core("config")
BaseBenchmarkConfig = _m.BaseBenchmarkConfig
fill_base = _m.fill_base
read_yaml = _m.read_yaml
derive_episode_seed = _m.derive_episode_seed
resolve_and_validate_plan = _m.resolve_and_validate_plan

ACTION_DIM: int = 78
ACTION_HAND_14_JOINTS: tuple[str, ...] = tuple(
    f"{side}_hand_{part}_joint"
    for side in ("left", "right")
    for part in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
)
ACTION_JOINT_NAMES: tuple[str, ...] = (
    *(f"motion_token_{i}" for i in range(64)),
    *ACTION_HAND_14_JOINTS,
)
CONTROL_HZ: int = 50
DEFAULT_MAX_STEPS: int = 9000  # 180.0 s @ 50 Hz control ticks

# Canonical 43 physical joints of Unitree G1 (29 body) + dual Dex3-1 (2 x 7 hand).
BODY_29_JOINTS: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

LEFT_HAND_STATE_JOINTS: tuple[str, ...] = (
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
)

RIGHT_HAND_STATE_JOINTS: tuple[str, ...] = (
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
)

GRAVITY_COMPONENTS: tuple[str, ...] = (
    "gravity_x",
    "gravity_y",
    "gravity_z",
)

# 43-joint orders used by upstream HumanoidDojo policy presets:
# - full46 / xr1_46 / groot_46: 29 body + 7 left hand + 7 right hand + 3 gravity
# - fastwam_43 / psi0_43 / xiaomi_43: 29 body + 7 left hand + 7 right hand
# - pi05_43: 15 legs/waist + 7 left arm + 7 left hand + 7 right arm + 7 right hand
JOINTS_BODY_FIRST_43: tuple[str, ...] = (
    *BODY_29_JOINTS,
    *LEFT_HAND_STATE_JOINTS,
    *RIGHT_HAND_STATE_JOINTS,
)

JOINTS_PI05_43: tuple[str, ...] = (
    *BODY_29_JOINTS[:15],
    *BODY_29_JOINTS[15:22],
    *LEFT_HAND_STATE_JOINTS,
    *BODY_29_JOINTS[22:29],
    *RIGHT_HAND_STATE_JOINTS,
)

JOINTS_FULL_46: tuple[str, ...] = (
    *JOINTS_BODY_FIRST_43,
    *GRAVITY_COMPONENTS,
)

STATE_PRESETS: dict[str, tuple[str, ...]] = {
    "full46": JOINTS_FULL_46,
    "joints43": JOINTS_BODY_FIRST_43,
    "xr1_46": JOINTS_FULL_46,
    "groot_46": JOINTS_FULL_46,
    "pi05_43": JOINTS_PI05_43,
    "fastwam_43": JOINTS_BODY_FIRST_43,
    "psi0_43": JOINTS_BODY_FIRST_43,
    "xiaomi_43": JOINTS_BODY_FIRST_43,
}

# Official 40 public HumanoidDojo-Main tasks (paper v1.0 numbering).
APARTMENT_TASKS: tuple[str, ...] = tuple(f"H{i:02d}" for i in range(1, 11))
OFFICE_TASKS: tuple[str, ...] = tuple(f"O{i:02d}" for i in range(1, 11))
RETAIL_TASKS: tuple[str, ...] = tuple(f"R{i:02d}" for i in range(1, 11))
INDUSTRY_TASKS: tuple[str, ...] = tuple(f"I{i:02d}" for i in range(1, 11))
MAIN40_TASKS: tuple[str, ...] = (
    *APARTMENT_TASKS,
    *OFFICE_TASKS,
    *RETAIL_TASKS,
    *INDUSTRY_TASKS,
)

BLM_TASKS: tuple[str, ...] = (
    "H01", "H02", "H03",
    "O01", "O02", "O03",
    "R01", "R02", "R03",
    "I01", "I02", "I03",
)
ELM_TASKS: tuple[str, ...] = (
    "H04", "H05", "H06", "H07", "H08",
    "O04", "O05", "O06", "O07", "O08",
    "R04", "R05", "R06", "R07", "R08",
    "I04", "I05", "I06", "I07", "I08",
)
CLM_TASKS: tuple[str, ...] = (
    "H09", "H10",
    "O09", "O10",
    "R09", "R10",
    "I09", "I10",
)

NAMED_SUITES: dict[str, tuple[str, ...]] = {
    "main40": MAIN40_TASKS,
    "industrial": INDUSTRY_TASKS,
    "smoke4": ("H01", "O01", "R01", "I01"),
    "h01": ("H01",),
    "all": MAIN40_TASKS,
    "apartment": APARTMENT_TASKS,
    "office": OFFICE_TASKS,
    "retail": RETAIL_TASKS,
    "industry": INDUSTRY_TASKS,
    "blm": BLM_TASKS,
    "elm": ELM_TASKS,
    "clm": CLM_TASKS,
}

# Official public task prompts (paper / leaderboard v1.0).
PUBLIC_TASK_PROMPTS: dict[str, str] = {
    "H01": "Pick up the cardboard box from the table.",
    "H02": "Pick up the bowl from the table and place it in the kitchen sink.",
    "H03": "Grasp the frying pan on the stovetop by its handle, carry it to the dining table behind you, place it on the table, and release it so it remains stable for at least one second.",
    "H04": "Open the washing machine door by directly contacting the door, and keep it open and stable.",
    "H05": "Set the fallen soap dispenser bottle upright on the countertop and release it so it remains stable.",
    "H06": "Pick up the upright teddy bear from the bed and place it on the adjacent table.",
    "H07": "Pick up the cup from the dining table and place it on the coffee table.",
    "H08": "Open the refrigerator, take an apple from the shelf, place it in the kitchen sink, and release it so it remains stable.",
    "H09": "Pick up the bottle from the table, open the trash bin using its foot pedal, put the bottle inside, then release the pedal and let the lid close.",
    "H10": "Pick up the teddy bear from the table with the lamp on the left and put it into the storage box on the stool. Then lift the box with both arms, place it on the desk, and release it.",
}

VALID_CAMERA_SOURCES: tuple[str, ...] = ("ego_view", "overview")
DEFAULT_CAMERA_MAP: dict[str, str] = {
    "image/ego_view": "ego_view",
}
RENDER_BACKENDS: tuple[str, ...] = ("isaac", "mujoco")


def _read_benchmarks_yaml(path: Path | None = None) -> dict[str, Any]:
    target = path or (Path.home() / ".PhyAgentOS" / "benchmarks.yaml")
    if not target.is_file():
        return {}
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def resolve_cache_dir(configured: str | None = None) -> str:
    """Resolve external HumanoidDojo cache root containing `xr1-runtime` and `full40`."""
    candidates: list[str] = []
    if configured:
        candidates.append(configured)
    env_dir = os.environ.get("HUMANOIDDOJO_CACHE_DIR", "").strip()
    if env_dir:
        candidates.append(env_dir)
    bench_cfg = _read_benchmarks_yaml()
    hd_cfg = bench_cfg.get("humanoiddojo")
    if isinstance(hd_cfg, dict) and hd_cfg.get("cache_dir"):
        candidates.append(str(hd_cfg["cache_dir"]))
    for cand in candidates:
        return str(Path(os.path.expandvars(cand)).expanduser().resolve())
    return str((Path.home() / ".PhyAgentOS" / "cache" / "humanoiddojo").resolve())


def resolve_isaac_python(configured: str | None = None, cache_dir: str | None = None) -> str | None:
    """Resolve Python 3.11 interpreter equipped with Isaac Sim 5.1 + MuJoCo 3.3.1."""
    candidates: list[str] = []
    if configured:
        candidates.append(configured)
    env_py = os.environ.get("HUMANOIDDOJO_ISAAC_PYTHON", "").strip()
    if env_py:
        candidates.append(env_py)
    bench_cfg = _read_benchmarks_yaml()
    hd_cfg = bench_cfg.get("humanoiddojo")
    if isinstance(hd_cfg, dict) and hd_cfg.get("isaac_python"):
        candidates.append(str(hd_cfg["isaac_python"]))

    root = Path(resolve_cache_dir(cache_dir))
    candidates.append(str(root / "isaac-env" / "bin" / "python"))

    for cand in candidates:
        # Preserve venv symlink path without dereferencing to base interpreter!
        p = Path(os.path.expandvars(cand)).expanduser().absolute()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def resolve_suite_tasks(suite: str, custom_tasks: list[str] | None = None) -> list[str]:
    """Resolve a suite name or comma-separated public task IDs to canonical public IDs."""
    key = (suite or "").strip()
    if not key:
        raise ValueError("suite must not be empty")
    lower = key.lower()
    if lower in NAMED_SUITES:
        return list(NAMED_SUITES[lower])
    if lower == "custom":
        if not custom_tasks:
            raise ValueError("suite=custom requires a non-empty custom_tasks list")
        raw_items = list(custom_tasks)
    else:
        raw_items = [part.strip().upper() for part in key.split(",") if part.strip()]
    if not raw_items:
        raise ValueError(f"Unknown or empty suite: {suite!r}")
    valid = set(MAIN40_TASKS)
    resolved: list[str] = []
    for item in raw_items:
        tid = str(item).strip().upper()
        if tid not in valid:
            raise ValueError(
                f"Unknown HumanoidDojo-Main task {item!r}; expected suite in "
                f"{sorted(NAMED_SUITES)} or task IDs in H01..H10/O01..O10/R01..R10/I01..I10"
            )
        if tid not in resolved:
            resolved.append(tid)
    return resolved


def _normalize_camera_map(raw: Any) -> dict[str, str]:
    if raw is None:
        raw = DEFAULT_CAMERA_MAP
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"camera_map must be a non-empty mapping, got {raw!r}")
    out: dict[str, str] = {}
    for ch, src in raw.items():
        ch_name = str(ch).strip()
        src_name = str(src).strip().lower()
        if not ch_name:
            raise ValueError("camera_map contains empty Dora channel name")
        if src_name in ("ego", "ego_view", "torso", "front", "head"):
            src_name = "ego_view"
        elif src_name in ("overview", "third_person"):
            src_name = "overview"
        else:
            raise ValueError(
                f"camera_map[{ch_name!r}] unknown camera {src!r}; expected ego_view or overview"
            )
        out[ch_name] = src_name
    return out


@dataclass
class HumanoidDojoConfig(BaseBenchmarkConfig):
    benchmark: str = "humanoiddojo"
    policy_id: str = "policy"
    suite: str = "main40"
    max_steps: int = DEFAULT_MAX_STEPS
    state_preset: str = "full46"
    render_backend: str = "isaac"
    render_stride: int = 10
    camera_height: int = 480
    camera_width: int = 640
    camera_map: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_CAMERA_MAP)
    )
    cache_dir: str | None = None
    isaac_python: str | None = None
    isaac_gpu: int = 0
    isaac_startup_timeout_s: int = 600
    isaac_request_timeout_s: int = 180
    fresh_random_init: bool = False
    init_states_per_task: int = 20
    custom_tasks: list[str] = field(default_factory=list)

    BUILTIN_MAX_STEPS: ClassVar[dict[str, int]] = {
        name: DEFAULT_MAX_STEPS for name in (*NAMED_SUITES.keys(), "custom")
    }


def parse_config_dict(data: dict[str, Any]) -> HumanoidDojoConfig:
    cfg = HumanoidDojoConfig()
    fill_base(cfg, data)

    cfg.state_preset = str(data.get("state_preset", cfg.state_preset)).strip()
    if cfg.state_preset not in STATE_PRESETS:
        raise ValueError(
            f"state_preset must be one of {sorted(STATE_PRESETS)}, got {cfg.state_preset!r}"
        )

    env_backend = os.environ.get("HUMANOIDDOJO_RENDER_BACKEND", "").strip()
    cfg.render_backend = str(
        env_backend or data.get("render_backend", cfg.render_backend)
    ).strip().lower()
    if cfg.render_backend not in RENDER_BACKENDS:
        raise ValueError(
            f"render_backend must be one of {RENDER_BACKENDS}, got {cfg.render_backend!r}"
        )

    cfg.render_stride = int(data.get("render_stride", cfg.render_stride))
    if cfg.render_stride < 1:
        raise ValueError(f"render_stride must be >= 1, got {cfg.render_stride}")

    cfg.camera_height = int(data.get("camera_height", cfg.camera_height))
    cfg.camera_width = int(data.get("camera_width", cfg.camera_width))
    if cfg.camera_height <= 0 or cfg.camera_width <= 0:
        raise ValueError("camera_height and camera_width must be positive")

    cfg.camera_map = _normalize_camera_map(data.get("camera_map"))

    raw_custom = data.get("custom_tasks")
    if raw_custom is not None:
        if isinstance(raw_custom, str):
            cfg.custom_tasks = [s.strip().upper() for s in raw_custom.split(",") if s.strip()]
        elif isinstance(raw_custom, (list, tuple)):
            cfg.custom_tasks = [str(s).strip().upper() for s in raw_custom if str(s).strip()]
        else:
            raise ValueError(f"custom_tasks must be list or string, got {raw_custom!r}")

    # Validate default suite and all whitelisted suites upfront.
    resolve_suite_tasks(cfg.suite, cfg.custom_tasks)
    for s in cfg.suites:
        resolve_suite_tasks(s, cfg.custom_tasks)

    cfg.cache_dir = resolve_cache_dir(data.get("cache_dir"))
    cfg.isaac_python = resolve_isaac_python(data.get("isaac_python"), cfg.cache_dir)

    env_gpu = os.environ.get("HUMANOIDDOJO_ISAAC_GPU", "").strip()
    cfg.isaac_gpu = int(env_gpu) if env_gpu else int(data.get("isaac_gpu", cfg.isaac_gpu))
    if cfg.isaac_gpu < 0:
        raise ValueError(f"isaac_gpu must be >= 0, got {cfg.isaac_gpu}")

    cfg.isaac_startup_timeout_s = int(
        data.get("isaac_startup_timeout_s", cfg.isaac_startup_timeout_s)
    )
    cfg.isaac_request_timeout_s = int(
        data.get("isaac_request_timeout_s", cfg.isaac_request_timeout_s)
    )
    cfg.fresh_random_init = bool(data.get("fresh_random_init", cfg.fresh_random_init))
    cfg.init_states_per_task = int(
        data.get("init_states_per_task", cfg.init_states_per_task)
    )
    if not 1 <= cfg.init_states_per_task <= 20:
        raise ValueError(
            f"init_states_per_task must be in 1..20, got {cfg.init_states_per_task}"
        )

    for attr, env_key in (
        ("result_dir", "HUMANOIDDOJO_RESULT_DIR"),
        ("record_dir", "HUMANOIDDOJO_RECORD_DIR"),
    ):
        override = os.environ.get(env_key, "").strip()
        if override:
            setattr(cfg, attr, override)

    return cfg


HumanoidDojoConfig.from_dict = staticmethod(parse_config_dict)  # type: ignore[attr-defined]
HumanoidDojoConfig.from_node_config = staticmethod(parse_config_dict)  # type: ignore[attr-defined]


def load_config(path: str | Path) -> HumanoidDojoConfig:
    return parse_config_dict(read_yaml(path))
