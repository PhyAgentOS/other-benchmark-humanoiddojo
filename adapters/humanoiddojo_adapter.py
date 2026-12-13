"""HumanoidDojo Main40 benchmark adapter for PAOS Forge 1.x.

Wraps HumanoidDojo's official MuJoCo 3.3.1 (500 Hz) + NVIDIA GEAR-SONIC (50 Hz)
whole-body control loop, persistent Isaac Sim 5.1 RTX PathTracing camera worker
(or in-process MuJoCo EGL renderer), frozen 20-slot / fresh spatial resets, and
official OutcomeMonitor + StageObserver (`SR` + weighted `Progress Score (PS)`).
"""

from __future__ import annotations

import atexit
import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _import_core(name: str):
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


_adapter_mod = _import_core("adapter")
StepOutcome = _adapter_mod.StepOutcome

from config import (  # noqa: E402
    ACTION_DIM,
    CONTROL_HZ,
    HumanoidDojoConfig,
    PUBLIC_TASK_PROMPTS,
    STATE_PRESETS,
    resolve_cache_dir,
    resolve_isaac_python,
    resolve_suite_tasks,
)


def _resolve_upstream_dojo_root() -> Path:
    """Locate packaged `upstream_dojo/` tree (or developer upstream checkout)."""
    here = Path(__file__).resolve().parents[1]
    bundled = here / "upstream_dojo"
    if (bundled / "portable" / "evaluation" / "core.py").is_file():
        return bundled
    env_root = os.environ.get("HUMANOIDDOJO_REPO_ROOT", "").strip()
    if env_root:
        cand = Path(env_root).expanduser().resolve()
        if (cand / "portable" / "evaluation" / "core.py").is_file():
            return cand
    dev_cand = here.parent / "upstream" / "HumanoidDojo-Benchmark"
    if (dev_cand / "portable" / "evaluation" / "core.py").is_file():
        return dev_cand
    raise FileNotFoundError(
        "Cannot locate HumanoidDojo upstream evaluation modules (`upstream_dojo/`)"
    )


def _python_base_libdir(python_exe: Path) -> str | None:
    """Resolve `lib/` directory for venvs backed by a standalone CPython build."""
    venv_root = python_exe.parent.parent
    cfg_file = venv_root / "pyvenv.cfg"
    if cfg_file.is_file():
        for line in cfg_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith("home"):
                _, _, rhs = line.partition("=")
                home_dir = Path(rhs.strip())
                cand = home_dir.parent / "lib"
                if cand.is_dir():
                    return str(cand)
    cand = venv_root / "lib"
    return str(cand) if cand.is_dir() else None


def _coerce_rgb_hwc(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[:2] != (height, width):
        import cv2

        arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(arr, dtype=np.uint8)


class _SuiteView:
    """Read-only view for `describe(suite=...)` and `plan_source(adapter, suite)`."""

    def __init__(self, parent: HumanoidDojoAdapter, suite: str) -> None:
        self._parent = parent
        self.suite = suite
        self.tasks = resolve_suite_tasks(suite, parent.cfg.custom_tasks)

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    @property
    def num_tasks(self) -> int:
        return len(self.tasks)

    def num_init_states(self, task_id: int) -> int:
        if not 0 <= task_id < len(self.tasks):
            raise IndexError(f"task_id {task_id} out of range for suite {self.suite!r}")
        return int(self._parent.cfg.init_states_per_task)

    def task_language(self, task_id: int) -> str:
        public_task = self.tasks[task_id]
        return self._parent.prompt_for_public_task(public_task)

    def state_joint_names(self) -> list[str]:
        return self._parent.state_joint_names()

    def reproducibility(self) -> dict[str, Any]:
        return self._parent.reproducibility(suite=self.suite)


class HumanoidDojoAdapter:
    """PAOS Forge 1.x BenchmarkAdapter for HumanoidDojo-Main (40 tasks)."""

    RECORD_FPS: float = 50.0
    POST_RESET_COMMAND_SETTLE_S: float = 0.2

    def __init__(
        self,
        cfg: HumanoidDojoConfig,
        *,
        log: Callable[[str], None] = print,
    ) -> None:
        self.cfg = cfg
        self._log = log
        self._upstream_root = _resolve_upstream_dojo_root()
        self._numbering = json.loads(
            (self._upstream_root / "benchmark" / "manifests" / "task-numbering.json").read_text(
                encoding="utf-8"
            )
        )
        self._public_to_runtime: dict[str, str] = dict(self._numbering["public_to_runtime"])
        self._runtime_to_public: dict[str, str] = dict(self._numbering["runtime_to_public"])

        # Lazily loaded deployment config & paths
        self._runtime_loaded = False
        self._cache_root: Path | None = None
        self._xr1_root: Path | None = None
        self._full40_bundle: Path | None = None
        self._prepared_ws: Path | None = None
        self._dep_cfg: dict[str, Any] = {}
        self._runtime_prompts: dict[str, str] = {}

        # Persistent Isaac Sim 5.1 renderer worker state
        self._isaac_tmpdir: Path | None = None
        self._isaac_proc: subprocess.Popen[bytes] | None = None
        self._isaac_log_handle: Any = None
        self._isaac_sock: Path | None = None

        # Active episode objects
        self._ep_tmpdir: Path | None = None
        self._env: Any = None
        self._sonic_adapter: Any = None
        self._sonic_controller: Any = None
        self._sonic_encoder: Any = None
        self._isaac_obs: Any = None
        self._mj_ego_renderer: Any = None
        self._mj_overview_renderer: Any = None
        self._outcome_monitor: Any = None
        self._restore_stage_tap: Callable[[], None] | None = None

        self._active_public_task: str = ""
        self._active_internal_task: str = ""
        self._active_trial: int = 0
        self._active_prompt: str = ""
        self._control_step_idx: int = 0
        self._physics_step_idx: int = 0
        self._cached_ego_rgb: np.ndarray | None = None
        self._cached_overview_rgb: np.ndarray | None = None
        self._joint_index_by_name: dict[str, int] = {}
        self._terminal_closed: bool = False
        self._last_terminal_result: dict[str, Any] | None = None

        atexit.register(self.close)

    # ---------------------------------------------------------------- metadata

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    @property
    def tasks(self) -> list[str]:
        return resolve_suite_tasks(self.cfg.suite, self.cfg.custom_tasks)

    @property
    def num_tasks(self) -> int:
        return len(self.tasks)

    def num_init_states(self, task_id: int) -> int:
        if not 0 <= task_id < self.num_tasks:
            raise IndexError(f"task_id {task_id} out of range 0..{self.num_tasks - 1}")
        return int(self.cfg.init_states_per_task)

    def state_joint_names(self) -> list[str]:
        return list(STATE_PRESETS[self.cfg.state_preset])

    def suite_view(self, suite: str) -> _SuiteView:
        return _SuiteView(self, suite)

    def prompt_for_public_task(self, public_task: str) -> str:
        internal = self._public_to_runtime[public_task]
        if not self._runtime_prompts:
            cache_root = Path(resolve_cache_dir(self.cfg.cache_dir))
            cfg_file = cache_root / "xr1-runtime" / "runtime" / "xr1-741" / "deployment" / "config.json"
            if cfg_file.is_file():
                try:
                    data = json.loads(cfg_file.read_text(encoding="utf-8"))
                    self._runtime_prompts = dict(data.get("task_prompts") or {})
                except Exception:
                    pass
        if internal in self._runtime_prompts:
            return str(self._runtime_prompts[internal])
        return PUBLIC_TASK_PROMPTS.get(public_task, f"Complete HumanoidDojo task {public_task}.")

    def task_language(self, task_id: int) -> str:
        return self.prompt_for_public_task(self.tasks[task_id])

    def reproducibility(self, suite: str | None = None) -> dict[str, Any]:
        return {
            "suite": suite or self.cfg.suite,
            "control_hz": CONTROL_HZ,
            "physics_hz": 500,
            "action_space": "sonic64+hands14",
            "state_preset": self.cfg.state_preset,
            "render_backend": self.cfg.render_backend,
            "render_stride": self.cfg.render_stride,
            "fresh_random_init": self.cfg.fresh_random_init,
            "scoring_version": self._numbering.get("scoring_version", "phase-completion-v1-20261203"),
            "public_numbering_version": self._numbering.get("public_version", "user-reordered-20261128-v2"),
            "formal_baseline": False,
        }

    # ---------------------------------------------------- runtime & scene prep

    def _ensure_runtime(self) -> None:
        if self._runtime_loaded:
            return
        cache_root = Path(resolve_cache_dir(self.cfg.cache_dir))
        xr1_root = cache_root / "xr1-runtime"
        full40_bundle = cache_root / "full40" / "bundle"
        if not full40_bundle.is_dir() and (cache_root / "full40" / "assets-manifest.json").is_file():
            full40_bundle = cache_root / "full40"

        dep_cfg_path = xr1_root / "runtime" / "xr1-741" / "deployment" / "config.json"
        if not dep_cfg_path.is_file() or not (full40_bundle / "assets-manifest.json").is_file():
            raise FileNotFoundError(
                f"HumanoidDojo external scene/controller runtime not prepared under {cache_root}. "
                "Run `humanoiddojo_benchmark --prepare-resources` (or Skill `prepare.py`) first."
            )

        dep_cfg = json.loads(dep_cfg_path.read_text(encoding="utf-8"))
        service_dir = xr1_root / "runtime" / "xr1-741" / "active" / "releases" / "outcome_compact_v2_20261202"
        eval_dir = self._upstream_root / "portable" / "evaluation"

        for p in reversed(
            [
                str(eval_dir),
                str(service_dir),
                str(dep_cfg["batch_dir"]),
                str(dep_cfg["scoring_dir"]),
                str(dep_cfg["humanoidbench_root"]),
                str(dep_cfg["controller_dir"]),
            ]
        ):
            if p not in sys.path:
                sys.path.insert(0, p)

        self._cache_root = cache_root
        self._xr1_root = xr1_root
        self._full40_bundle = full40_bundle
        self._prepared_ws = cache_root / "prepared_scenes"
        self._dep_cfg = dep_cfg
        self._runtime_prompts = dict(dep_cfg.get("task_prompts") or {})
        self._runtime_loaded = True

    def _ensure_task_extracted(self, public_task: str) -> dict[str, Any]:
        self._ensure_runtime()
        assert self._prepared_ws is not None and self._full40_bundle is not None and self._xr1_root is not None
        from prepare import prepare as prepare_scenes

        internal_task = self._public_to_runtime[public_task]
        manifest_file = self._prepared_ws / "assets-manifest.json"
        need_prepare = True
        if manifest_file.is_file():
            try:
                existing = json.loads(manifest_file.read_text(encoding="utf-8"))
                task_entry = existing.get("tasks", {}).get(internal_task)
                if task_entry and Path(task_entry["model"]).is_file():
                    need_prepare = False
            except Exception:
                need_prepare = True

        if need_prepare:
            self._log(f"Preparing frozen scene assets for task {public_task} (internal={internal_task})...")
            prepare_scenes(
                {
                    "scene_bundle": str(self._full40_bundle),
                    "workspace": str(self._prepared_ws),
                    "reference_runtime": str(self._xr1_root),
                },
                [public_task],
            )
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        return copy.deepcopy(manifest["tasks"][internal_task])

    def _ensure_isaac_worker(self) -> Path:
        """Start persistent single-GPU Isaac Sim 5.1 renderer worker if needed."""
        self._ensure_runtime()
        if (
            self._isaac_proc is not None
            and self._isaac_proc.poll() is None
            and self._isaac_sock is not None
            and self._isaac_sock.exists()
        ):
            return self._isaac_sock

        self._stop_isaac_worker()
        isaac_py = resolve_isaac_python(self.cfg.isaac_python, self.cfg.cache_dir)
        if not isaac_py:
            raise FileNotFoundError(
                "render_backend=isaac requires an Isaac Sim 5.1 Python 3.11 interpreter. "
                "Set `HUMANOIDDOJO_ISAAC_PYTHON` or `isaac_python` in benchmark.yaml, "
                "or set `render_backend: mujoco` for headless MuJoCo EGL rendering."
            )

        assert self._xr1_root is not None and self._full40_bundle is not None and self._prepared_ws is not None
        service_dir = self._xr1_root / "runtime" / "xr1-741" / "active" / "releases" / "outcome_compact_v2_20261202"
        tmpdir = Path(tempfile.mkdtemp(prefix=f"hd_isaac_{os.getpid()}_", dir="/tmp"))
        render_sock = tmpdir / "render.sock"
        renderer_out = tmpdir / "renderer"
        renderer_out.mkdir(parents=True, exist_ok=True)
        req_path = tmpdir / "request.json"
        vulkan_gpu = int(
            os.environ.get("HUMANOIDDOJO_ISAAC_VULKAN_GPU", str(self.cfg.isaac_gpu)).strip()
        )
        req_payload = {
            "service_dir": str(service_dir),
            "batch_dir": str(self._dep_cfg["batch_dir"]),
            "scene_bundle": str(self._full40_bundle),
            "renderer_output": str(renderer_out),
            "render_socket": str(render_sock),
            "gpu": vulkan_gpu,
            "physics_gpu": 0,
            "assets_manifest": str(self._prepared_ws / "assets-manifest.json"),
        }
        req_path.write_text(json.dumps(req_payload, indent=2) + "\n", encoding="utf-8")

        child_env = dict(
            os.environ,
            OMNI_KIT_ACCEPT_EULA="YES",
            PYTHONUNBUFFERED="1",
            MUJOCO_GL="disable",
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=str(self.cfg.isaac_gpu),
        )
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "PYOPENGL_PLATFORM"):
            child_env.pop(key, None)
        libdir = _python_base_libdir(Path(isaac_py))
        if libdir:
            child_env["LD_LIBRARY_PATH"] = libdir

        log_path = tmpdir / "isaac_worker.log"
        log_f = log_path.open("w", encoding="utf-8")
        worker_script = Path(__file__).resolve().parents[1] / "scripts" / "run_isaac_renderer.py"
        self._log(
            f"Starting persistent Isaac Sim 5.1 RTX renderer on physical GPU {self.cfg.isaac_gpu}..."
        )
        proc = subprocess.Popen(
            [isaac_py, "-B", "-u", str(worker_script), "--request", str(req_path)],
            env=child_env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._isaac_tmpdir = tmpdir
        self._isaac_proc = proc
        self._isaac_log_handle = log_f
        self._isaac_sock = render_sock

        t0 = time.monotonic()
        while not render_sock.exists():
            if proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                self._stop_isaac_worker()
                raise RuntimeError(
                    f"Isaac Sim 5.1 renderer exited during startup (rc={proc.returncode}):\n{tail}"
                )
            if time.monotonic() - t0 > self.cfg.isaac_startup_timeout_s:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                self._stop_isaac_worker()
                raise TimeoutError(
                    f"Isaac Sim 5.1 renderer timed out after {self.cfg.isaac_startup_timeout_s}s:\n{tail}"
                )
            time.sleep(0.5)

        self._log(f"Isaac Sim 5.1 RTX renderer ready in {time.monotonic() - t0:.1f}s")
        return render_sock

    def _stop_isaac_worker(self) -> None:
        proc, self._isaac_proc = self._isaac_proc, None
        if proc is not None:
            try:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
                except Exception:
                    pass
        if self._isaac_log_handle is not None:
            try:
                self._isaac_log_handle.close()
            except Exception:
                pass
            self._isaac_log_handle = None
        self._isaac_sock = None
        if self._isaac_tmpdir is not None:
            shutil.rmtree(self._isaac_tmpdir, ignore_errors=True)
            self._isaac_tmpdir = None

    # ------------------------------------------------------ episode lifecycle

    def _teardown_episode(self) -> None:
        if self._outcome_monitor is not None and not self._terminal_closed:
            try:
                self._outcome_monitor.close("manual")
            except Exception:
                pass
        self._outcome_monitor = None
        self._terminal_closed = True

        if self._restore_stage_tap is not None:
            try:
                self._restore_stage_tap()
            except Exception:
                pass
            self._restore_stage_tap = None

        for obj_attr in ("_isaac_obs", "_mj_ego_renderer", "_mj_overview_renderer", "_sonic_controller", "_env"):
            obj = getattr(self, obj_attr, None)
            setattr(self, obj_attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass

        self._sonic_adapter = None
        self._sonic_encoder = None
        if self._ep_tmpdir is not None:
            shutil.rmtree(self._ep_tmpdir, ignore_errors=True)
            self._ep_tmpdir = None

    def reset_episode(
        self, task_id: int, init_state_id: int, run_index: int, episode_seed: int
    ) -> dict[str, Any]:
        self._teardown_episode()
        public_task = self.tasks[task_id]
        internal_task = self._public_to_runtime[public_task]
        task_spec = self._ensure_task_extracted(public_task)

        if not 0 <= init_state_id < len(task_spec["cases"]):
            raise IndexError(
                f"init_state_id {init_state_id} out of range for {public_task} (0..{len(task_spec[cases]) - 1})"
            )

        import mujoco as mj
        from camera_profile import apply_camera
        from g1_humanoidbench_bridge import SonicAdapter
        from native_worker import load_environment, restore, settle
        from scene_queue import RULE_ID
        from simulation_visibility import apply_live_visibility
        from sonic_policy_backend import SonicMotionEncoder, SonicPolicyBackend

        ep_dir = Path(tempfile.mkdtemp(prefix=f"hd_ep_{public_task}_", dir="/tmp"))
        self._ep_tmpdir = ep_dir

        # Ensure persistent Isaac worker is running BEFORE loading episode env if needed.
        if self.cfg.render_backend == "isaac":
            sock = self._ensure_isaac_worker()
            os.environ["GUOBENCH_RENDER_SOCKET"] = str(sock)

        env = load_environment(copy.deepcopy(task_spec))
        self._env = env
        sonic_root = Path(self._dep_cfg["sonic_root"])
        sonic_adapter = SonicAdapter(env, sonic_root)
        self._sonic_adapter = sonic_adapter

        if self.cfg.fresh_random_init:
            from g1_spatial_randomization import SpatialRandomizer
            from humanoidbench.layout import snapshot_model

            env._layout_base = snapshot_model(env.model)
            spawn = env.task.get("robot_spawn")
            spawn_tuple = (*spawn["xy"], spawn["yaw"]) if spawn else None
            randomizer = SpatialRandomizer(env, seed=int(episode_seed), enabled=True)
            receipt = randomizer.reset(adapter=sonic_adapter, spawn=spawn_tuple)
            if receipt.get("status") != "accepted":
                raise RuntimeError(f"SpatialRandomizer failed for {public_task}: {receipt}")
            case = task_spec["cases"][init_state_id]
            evidence = {"status": "accepted", "task": internal_task, "randomization": receipt}
        else:
            case = task_spec["cases"][init_state_id]
            evidence = json.loads(Path(case["manifest"]).read_text(encoding="utf-8"))
            restore(env, sonic_adapter, case)

        apply_live_visibility(env.model, mj, internal_task)
        cam_override = self._dep_cfg.get("camera_overrides", {}).get(internal_task)
        if cam_override:
            apply_camera(env, cam_override)

        # Build joint qpos lookup map (`left_hip_pitch_joint` -> qpos index).
        self._joint_index_by_name = {
            name.removeprefix("g1_"): int(q_idx)
            for name, q_idx in zip(sonic_adapter.names, sonic_adapter.qa, strict=True)
        }

        encoder = SonicMotionEncoder(sonic_root=sonic_root)
        controller = SonicPolicyBackend(
            env.model, env.data, sonic_adapter, sonic_root=sonic_root
        )
        self._sonic_encoder = encoder
        self._sonic_controller = controller

        # 2.0-second (100 control ticks = 1,000 physics steps) SONIC stance settle.
        settle(env, sonic_adapter, encoder, controller)
        if not (np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all()):
            raise RuntimeError(f"Nonfinite MuJoCo state after 2.0s SONIC settle on {public_task}")

        # Attach official OutcomeMonitor + StageObserver tap for scored phase.
        identity = {
            "checkpoint": self.cfg.policy_id or "paos_policy",
            "task": internal_task,
            "trial": int(init_state_id),
            "seed": int(episode_seed),
            "checkpoint_sha256": "paos_runtime",
            "smoke_test": False,
            "max_control_steps": int(self.cfg.max_steps),
            "formal_denominator": 0,
        }
        manifest_payload = {
            **identity,
            "control_hz": CONTROL_HZ,
            "physics_dt": 0.002,
            "ruleset": RULE_ID,
            "initial_sha256": case["sha256"],
            "model_sha256": task_spec["model_sha256"],
            "policy_prompt": self.prompt_for_public_task(public_task),
            "trajectory_fps": 50,
        }
        (ep_dir / "episode_manifest.json").write_text(
            json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
        )

        import outcome_monitor
        from stage_observer import install_outcome_tap

        self._restore_stage_tap = install_outcome_tap(
            outcome_monitor, self._dep_cfg["scoring_dir"]
        )
        monitor = outcome_monitor.OutcomeMonitor(
            env, ep_dir, identity, evidence, task_spec
        )
        monitor.check()
        self._outcome_monitor = monitor
        self._terminal_closed = False
        self._last_terminal_result = None

        # Hook env.step so every 500 Hz physics step feeds OutcomeMonitor & StageObserver.
        native_step = env.step

        def _hooked_step() -> None:
            native_step()
            self._physics_step_idx += 1
            if self._outcome_monitor is not None and not self._terminal_closed:
                self._outcome_monitor.capture_step()

        env.step = _hooked_step

        # Set up camera renderer(s)
        needed_sources = set(self.cfg.camera_map.values())
        if self.cfg.render_backend == "isaac":
            from shared_renderer import SharedObservation

            obs_dir = ep_dir / "obs"
            obs_dir.mkdir(parents=True, exist_ok=True)
            settings = {
                **self._dep_cfg["rendering"],
                "task_id": internal_task,
                "save_observations": False,
                "startup_timeout_s": self.cfg.isaac_startup_timeout_s,
                "request_timeout_s": self.cfg.isaac_request_timeout_s,
            }
            self._isaac_obs = SharedObservation(env, settings, obs_dir)
        else:
            self._mj_ego_renderer = mj.Renderer(
                env.model, height=self.cfg.camera_height, width=self.cfg.camera_width
            )

        if "overview" in needed_sources:
            self._mj_overview_renderer = mj.Renderer(
                env.model, height=self.cfg.camera_height, width=self.cfg.camera_width
            )

        self._active_public_task = public_task
        self._active_internal_task = internal_task
        self._active_trial = int(init_state_id)
        self._active_prompt = self.prompt_for_public_task(public_task)
        self._control_step_idx = 0
        self._physics_step_idx = 0
        self._cached_ego_rgb = None
        self._cached_overview_rgb = None

        return self._build_observation(force_render=True)

    def _compute_state_vector(self) -> np.ndarray:
        from sonic_policy_backend import native_gravity_direction

        assert self._env is not None and self._sonic_adapter is not None
        qpos = self._env.data.qpos
        root_quat = qpos[self._sonic_adapter.rootqa + 3 : self._sonic_adapter.rootqa + 7]
        gravity = native_gravity_direction(root_quat)
        grav_map = {
            "gravity_x": float(gravity[0]),
            "gravity_y": float(gravity[1]),
            "gravity_z": float(gravity[2]),
        }
        names = self.state_joint_names()
        values = np.empty(len(names), dtype=np.float32)
        for idx, jname in enumerate(names):
            if jname in grav_map:
                values[idx] = grav_map[jname]
            else:
                values[idx] = float(qpos[self._joint_index_by_name[jname]])
        return values

    def _render_ego(self) -> np.ndarray:
        assert self._env is not None
        if self.cfg.render_backend == "isaac":
            assert self._isaac_obs is not None
            raw = self._isaac_obs.rgb()
        else:
            assert self._mj_ego_renderer is not None
            self._mj_ego_renderer.update_scene(
                self._env.data,
                camera=self._env.camera_id,
                scene_option=self._env.options,
            )
            raw = self._mj_ego_renderer.render()
        return _coerce_rgb_hwc(raw, self.cfg.camera_height, self.cfg.camera_width)

    def _render_overview(self) -> np.ndarray:
        import mujoco as mj

        assert self._env is not None and self._mj_overview_renderer is not None
        cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self._env.model, cam)
        torso_id = mj.mj_name2id(self._env.model, mj.mjtObj.mjOBJ_BODY, "g1_torso_link")
        if torso_id >= 0:
            cam.lookat[:] = self._env.data.xpos[torso_id]
        cam.distance = 2.2
        cam.elevation = -22.0
        cam.azimuth = 135.0
        self._mj_overview_renderer.update_scene(
            self._env.data, camera=cam, scene_option=self._env.options
        )
        raw = self._mj_overview_renderer.render()
        return _coerce_rgb_hwc(raw, self.cfg.camera_height, self.cfg.camera_width)

    def _build_observation(self, *, force_render: bool) -> dict[str, Any]:
        should_render = (
            force_render
            or self._cached_ego_rgb is None
            or (self._control_step_idx % self.cfg.render_stride == 0)
        )
        needed_sources = set(self.cfg.camera_map.values())
        if should_render:
            if "ego_view" in needed_sources:
                self._cached_ego_rgb = self._render_ego()
            if "overview" in needed_sources:
                self._cached_overview_rgb = self._render_overview()

        images: dict[str, np.ndarray] = {}
        for channel, src in self.cfg.camera_map.items():
            if src == "ego_view":
                assert self._cached_ego_rgb is not None
                images[channel] = self._cached_ego_rgb
            else:
                assert self._cached_overview_rgb is not None
                images[channel] = self._cached_overview_rgb

        return {
            "state": self._compute_state_vector(),
            "images": images,
        }

    def _read_stage_metrics(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "public_task": self._active_public_task,
            "internal_task": self._active_internal_task,
            "trial": self._active_trial,
            "control_steps": self._control_step_idx,
            "physics_steps": self._physics_step_idx,
            "render_backend": self.cfg.render_backend,
            "progress_score": 0.0,
            "completed_stages": 0,
            "total_stages": 0,
        }
        stage_obj = getattr(self._outcome_monitor, "_stage", None)
        scorer = getattr(stage_obj, "scorer", None)
        if scorer is not None:
            try:
                snap = scorer.snapshot()
                ps = snap.get("process_score")
                phases = snap.get("phases") or []
                done_phases = sum(1 for p in phases if p.get("complete") is True)
                info["progress_score"] = float(ps) if ps is not None else 0.0
                info["completed_stages"] = int(done_phases)
                info["total_stages"] = int(len(phases))
                info["stage_status"] = snap.get("status")
            except Exception as exc:
                info["stage_error"] = f"{type(exc).__name__}: {exc}"
        stage_err = getattr(self._outcome_monitor, "_stage_error", None)
        if stage_err is not None:
            info["stage_error"] = str(stage_err)
        return info

    def _finalize_outcome(self, reason: str) -> dict[str, Any] | None:
        if self._outcome_monitor is not None and not self._terminal_closed:
            self._terminal_closed = True
            try:
                self._last_terminal_result = self._outcome_monitor.close(reason)
            except Exception:
                pass
        return self._last_terminal_result

    def step(self, action: np.ndarray) -> StepOutcome:
        from terminal_monitor import EpisodeTerminal

        act = np.asarray(action, dtype=np.float32).reshape(-1)
        if act.size != ACTION_DIM or not np.isfinite(act).all():
            raise ValueError(
                f"HumanoidDojo expects finite ({ACTION_DIM},) float32 action; got shape={act.shape}"
            )
        assert self._env is not None and self._sonic_controller is not None and self._sonic_adapter is not None

        done = False
        stop_reason = "running"
        try:
            command, _ = self._sonic_controller.step(act[:64], act[64:])
            for _ in range(10):
                self._sonic_adapter.apply_command(command)
                self._env.step()
                if not (
                    np.isfinite(self._env.data.qpos).all()
                    and np.isfinite(self._env.data.qvel).all()
                    and np.isfinite(self._env.data.ctrl).all()
                ):
                    raise RuntimeError("Nonfinite MuJoCo state")
        except EpisodeTerminal as term:
            done = True
            stop_reason = str(term.reason)
            self._last_terminal_result = term.snapshot
        except RuntimeError as exc:
            done = True
            stop_reason = f"physical_safety_stop: {exc}"

        self._control_step_idx += 1
        reaching_limit = self._control_step_idx >= int(self.cfg.max_steps)

        if done:
            verdict = self._finalize_outcome("terminated")
        elif reaching_limit:
            verdict = self._finalize_outcome("deadline")
            stop_reason = "control_step_limit"
        else:
            verdict = self._last_terminal_result

        status_str = str((verdict or {}).get("status") or "")
        success = status_str == "SUCCESS"
        if success:
            done = True

        metrics = self._read_stage_metrics()
        metrics["raw_stage_progress_score"] = float(metrics.get("progress_score", 0.0))
        metrics["raw_completed_stages"] = int(metrics.get("completed_stages", 0))
        if success:
            metrics["progress_score"] = 100.0
            if int(metrics.get("total_stages", 0)) > 0:
                metrics["completed_stages"] = int(metrics["total_stages"])
        metrics["outcome_status"] = status_str or ("RUNNING" if not (done or reaching_limit) else "TIMEOUT")
        metrics["stop_reason"] = stop_reason

        obs = self._build_observation(force_render=bool(done or reaching_limit))
        reward = float(metrics.get("progress_score", 0.0)) / 100.0
        return StepOutcome(
            obs=obs,
            reward=reward,
            done=done,
            success=success,
            metrics=metrics,
        )

    def to_state(self, obs: dict[str, Any]) -> np.ndarray | None:
        return np.asarray(obs["state"], dtype=np.float32)

    def to_images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        return dict(obs["images"])

    def aggregate(self, episode_metrics: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        total = max(int(self.cfg.total_episodes), len(episode_metrics), 1)
        successes = sum(
            1 for m in episode_metrics if str(m.get("outcome_status")) == "SUCCESS"
        )
        sr = successes / total
        ps_vals = [float(m.get("progress_score", 0.0)) for m in episode_metrics]
        mean_ps = float(sum(ps_vals) / total) if ps_vals else 0.0
        mean_stages = (
            float(sum(int(m.get("completed_stages", 0)) for m in episode_metrics) / len(episode_metrics))
            if episode_metrics
            else 0.0
        )

        by_task: dict[str, list[dict[str, Any]]] = {}
        for m in episode_metrics:
            t = str(m.get("public_task") or "unknown")
            by_task.setdefault(t, []).append(m)
        per_task = {
            t: {
                "episodes": len(rows),
                "successes": sum(1 for r in rows if r.get("outcome_status") == "SUCCESS"),
                "success_rate": sum(1 for r in rows if r.get("outcome_status") == "SUCCESS") / len(rows),
                "mean_progress_score": sum(float(r.get("progress_score", 0.0)) for r in rows) / len(rows),
            }
            for t, rows in sorted(by_task.items())
        }
        return (
            {"name": "success_rate", "value": sr, "max": 1.0},
            {
                "mean_progress_score": round(mean_ps, 4),
                "mean_completed_stages": round(mean_stages, 4),
                "render_backend": self.cfg.render_backend,
                "per_task": per_task,
                "formal_baseline": False,
            },
        )

    def close(self) -> None:
        self._teardown_episode()
        self._stop_isaac_worker()
