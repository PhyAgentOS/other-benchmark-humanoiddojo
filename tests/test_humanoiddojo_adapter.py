"""Unit, Forge 1.x contract, archive, and live simulator tests for `benchmark-humanoiddojo`."""

from __future__ import annotations

import json
import os
import stat
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from forge_msgs import JointCommand

from _core.adapter import ACTION_DIM_MISMATCH, StepOutcome
from _core.runner import BenchmarkRunner
from _core.session import bench_limits, capabilities_payload
from adapters.humanoiddojo_adapter import HumanoidDojoAdapter
from bench_tool.node import ServeToolLoop
from config import (
    ACTION_DIM,
    ACTION_JOINT_NAMES,
    HumanoidDojoConfig,
    STATE_PRESETS,
    resolve_cache_dir,
    resolve_suite_tasks,
)
from scripts.build_node_bundle import validate_node_archive


class _FakeDoraNode:
    def __init__(self) -> None:
        self.sent: list[tuple[str, Any]] = []

    def send_output(self, port_id: str, payload: Any, metadata: dict[str, Any] | None = None) -> None:
        self.sent.append((port_id, payload))


class _StubHumanoidDojoAdapter:
    """In-memory adapter stub for deterministic BenchmarkRunner & ServeToolLoop contract tests."""

    RECORD_FPS = 50.0

    def __init__(self, cfg: HumanoidDojoConfig) -> None:
        self.cfg = cfg
        self._step = 0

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
        return int(self.cfg.init_states_per_task)

    def state_joint_names(self) -> list[str]:
        return list(STATE_PRESETS[self.cfg.state_preset])

    def task_language(self, task_id: int) -> str:
        return f"Prompt for {self.tasks[task_id]}"

    def reproducibility(self) -> dict[str, Any]:
        return {"suite": self.cfg.suite, "action_space": "sonic64+hands14"}

    def reset_episode(self, task_id: int, init_state_id: int, run_index: int, episode_seed: int) -> dict[str, Any]:
        self._step = 0
        dim = len(self.state_joint_names())
        return {
            "state": np.zeros(dim, dtype=np.float32),
            "images": {
                ch: np.full((64, 64, 3), 120, dtype=np.uint8)
                for ch in self.cfg.camera_map
            },
        }

    def step(self, action: np.ndarray) -> StepOutcome:
        assert action.shape == (ACTION_DIM,)
        self._step += 1
        done = self._step >= 3
        ps = 100.0 if done else 54.55
        obs = {
            "state": np.ones(len(self.state_joint_names()), dtype=np.float32) * float(self._step),
            "images": {
                ch: np.full((64, 64, 3), 140, dtype=np.uint8)
                for ch in self.cfg.camera_map
            },
        }
        return StepOutcome(
            obs=obs,
            reward=ps / 100.0,
            done=done,
            success=done,
            metrics={
                "public_task": self.tasks[0],
                "progress_score": ps,
                "completed_stages": 3 if done else 1,
                "total_stages": 3,
                "outcome_status": "SUCCESS" if done else "RUNNING",
            },
        )

    def to_state(self, obs: dict[str, Any]) -> np.ndarray:
        return obs["state"]

    def to_images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        return obs["images"]

    def aggregate(self, episode_metrics: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        sr = sum(1 for m in episode_metrics if m.get("outcome_status") == "SUCCESS") / max(len(episode_metrics), 1)
        mean_ps = sum(float(m.get("progress_score", 0.0)) for m in episode_metrics) / max(len(episode_metrics), 1)
        return (
            {"name": "success_rate", "value": sr, "max": 1.0},
            {"mean_progress_score": mean_ps},
        )

    def close(self) -> None:
        pass


def test_suite_resolution_and_public_to_runtime_numbering() -> None:
    assert len(resolve_suite_tasks("main40")) == 40
    assert len(resolve_suite_tasks("apartment")) == 10
    assert len(resolve_suite_tasks("office")) == 10
    assert len(resolve_suite_tasks("retail")) == 10
    assert len(resolve_suite_tasks("industrial")) == 10
    assert resolve_suite_tasks("smoke4") == ["H01", "O01", "R01", "I01"]
    assert resolve_suite_tasks("h01") == ["H01"]
    assert resolve_suite_tasks("custom", ["H04", "R01"]) == ["H04", "R01"]
    assert resolve_suite_tasks("r01") == ["R01"]

    adapter = HumanoidDojoAdapter(HumanoidDojoConfig(suite="main40"))
    try:
        # Critical 25/40 public vs runtime remapping checks
        assert adapter._public_to_runtime["H01"] == "H01"
        assert adapter._public_to_runtime["H04"] == "H07"
        assert adapter._public_to_runtime["H09"] == "H10"
        assert adapter._public_to_runtime["H10"] == "H09"
        assert adapter._public_to_runtime["O01"] == "O03"
        assert adapter._public_to_runtime["R01"] == "R08"
        assert len(adapter._public_to_runtime) == 40
    finally:
        adapter.close()


def test_state_presets_and_78d_action_contract() -> None:
    assert ACTION_DIM == 78
    assert len(ACTION_JOINT_NAMES) == 78
    assert ACTION_JOINT_NAMES[0] == "motion_token_0"
    assert ACTION_JOINT_NAMES[63] == "motion_token_63"
    assert ACTION_JOINT_NAMES[64] == "left_hand_thumb_0_joint"
    assert ACTION_JOINT_NAMES[77] == "right_hand_middle_1_joint"

    assert len(STATE_PRESETS["full46"]) == 46
    assert STATE_PRESETS["full46"][-3:] == ("gravity_x", "gravity_y", "gravity_z")
    assert len(STATE_PRESETS["xr1_46"]) == 46
    assert len(STATE_PRESETS["joints43"]) == 43
    assert len(STATE_PRESETS["pi05_43"]) == 43
    assert set(STATE_PRESETS["joints43"]) == set(STATE_PRESETS["pi05_43"])


def test_config_validation() -> None:
    cfg = HumanoidDojoConfig.from_node_config(
        {
            "suite": "apartment",
            "task_ids": [0, 3],
            "init_state_ids": [0],
            "state_preset": "pi05_43",
            "render_backend": "mujoco",
            "camera_map": {"image_0": "ego", "overview_rgb": "third_person"},
        }
    )
    assert cfg.suite == "apartment"
    assert cfg.camera_map == {"image_0": "ego_view", "overview_rgb": "overview"}
    assert len(cfg.episode_plan()) == 2

    with pytest.raises(ValueError, match="state_preset"):
        HumanoidDojoConfig.from_node_config({"state_preset": "invalid_preset"})

    with pytest.raises(ValueError, match="render_backend"):
        HumanoidDojoConfig.from_node_config({"render_backend": "blender"})

    with pytest.raises(ValueError, match="camera_map"):
        HumanoidDojoConfig.from_node_config({"camera_map": {"image_0": "wrist_cam_99"}})


def test_capabilities_and_multi_suite_describe() -> None:
    cfg = HumanoidDojoConfig(
        suite="h01",
        serve=True,
        suites=["h01", "apartment", "main40"],
        camera_map={"image_0": "ego_view"},
    )
    adapter = HumanoidDojoAdapter(cfg)
    try:
        node = _FakeDoraNode()
        loop = ServeToolLoop(node, cfg, adapter)
        c_h01 = loop.capabilities_for("h01")
        assert c_h01["benchmark"] == "humanoiddojo"
        assert c_h01["action_dim"] == 78
        assert c_h01["num_tasks"] == 1
        assert len(c_h01["joint_names"]) == 46
        assert c_h01["camera_ids"] == ["image_0"]

        c_apt = loop.capabilities_for("apartment")
        assert c_apt["num_tasks"] == 10
        assert c_apt["tasks"][3]["name"] == "H04"

        c_main = loop.capabilities_for("main40")
        assert c_main["num_tasks"] == 40
    finally:
        adapter.close()


def test_runner_closed_loop_and_action_dim_mismatch(tmp_path: Path) -> None:
    cfg = HumanoidDojoConfig(
        suite="h01",
        task_ids=[0],
        init_state_ids=[0, 1],
        num_runs=1,
        max_steps=10,
        result_dir=str(tmp_path / "results"),
        record_dir="",
    )
    node = _FakeDoraNode()
    adapter = _StubHumanoidDojoAdapter(cfg)
    runner = BenchmarkRunner(node, cfg, adapter)
    runner.advance()

    valid_cmd = JointCommand.from_np(np.zeros(78, dtype=np.float32), list(ACTION_JOINT_NAMES), "position")
    while not runner.finished:
        runner.on_action(valid_cmd)

    assert runner.failure_code is None
    assert len(runner.result.episodes) == 2
    assert runner.result.successes == 2
    assert runner.result.primary_metric["value"] == pytest.approx(1.0)
    assert runner.result.metrics["mean_progress_score"] == pytest.approx(100.0)
    assert runner.result_path is not None and Path(runner.result_path).is_file()

    # Mismatched 7-D action must fail fast with machine-readable `action_dim_mismatch`
    node_bad = _FakeDoraNode()
    adapter_bad = _StubHumanoidDojoAdapter(cfg)
    runner_bad = BenchmarkRunner(node_bad, cfg, adapter_bad)
    runner_bad.advance()
    bad_cmd = JointCommand.from_np(np.zeros(7, dtype=np.float32), [f"a{i}" for i in range(7)], "position")
    runner_bad.on_action(bad_cmd)
    assert runner_bad.finished
    assert runner_bad.failure_code == ACTION_DIM_MISMATCH


def test_validate_node_archive_rules(tmp_path: Path) -> None:
    root_dir = tmp_path / "humanoiddojo_benchmark"
    root_dir.mkdir()
    exe = root_dir / "humanoiddojo_benchmark"
    exe.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    exe.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    (root_dir / "app").mkdir()
    (root_dir / "app" / "main.py").write_text("print(1)\n", encoding="utf-8")

    ok_tar = tmp_path / "ok.tar.gz"
    with tarfile.open(ok_tar, "w:gz") as tf:
        tf.add(root_dir, arcname="humanoiddojo_benchmark")
    assert validate_node_archive(ok_tar) == []

    # Non-executable entrypoint must be rejected
    exe.chmod(stat.S_IRUSR | stat.S_IWUSR)
    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        tf.add(root_dir, arcname="humanoiddojo_benchmark")
    errs = validate_node_archive(bad_tar)
    assert any("not executable" in e for e in errs)


@pytest.mark.skipif(
    not (Path(resolve_cache_dir(None)) / "xr1-runtime" / "runtime" / "xr1-741" / "deployment" / "config.json").is_file(),
    reason="External HumanoidDojo scene/controller runtime cache not installed on this host",
)
def test_live_h01_mujoco_sonic_and_stage_observer() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    cfg = HumanoidDojoConfig(
        suite="h01",
        render_backend="mujoco",
        render_stride=5,
        max_steps=10,
        camera_map={"image_0": "ego_view"},
    )
    adapter = HumanoidDojoAdapter(cfg)
    try:
        obs = adapter.reset_episode(task_id=0, init_state_id=0, run_index=0, episode_seed=0)
        state = adapter.to_state(obs)
        imgs = adapter.to_images(obs)
        assert state is not None and state.shape == (46,)
        assert np.isfinite(state).all()
        assert imgs["image_0"].shape == (480, 640, 3)
        assert imgs["image_0"].dtype == np.uint8
        assert imgs["image_0"].std() > 5.0

        out = adapter.step(np.zeros(78, dtype=np.float32))
        assert out.metrics["public_task"] == "H01"
        assert out.metrics["internal_task"] == "H01"
        assert out.metrics["total_stages"] == 3
        assert "stage_error" not in out.metrics
        assert out.metrics["outcome_status"] == "RUNNING"
    finally:
        adapter.close()


def test_terminal_success_promotes_progress_score_to_100() -> None:
    from types import SimpleNamespace

    cfg = HumanoidDojoConfig(suite="h01", render_backend="mujoco", max_steps=10)
    adapter = HumanoidDojoAdapter(cfg)
    try:
        adapter._active_public_task = "H01"
        adapter._active_internal_task = "H01"
        adapter._active_trial = 2
        adapter._env = SimpleNamespace(
            data=SimpleNamespace(
                qpos=np.zeros(60, dtype=np.float64),
                qvel=np.zeros(60, dtype=np.float64),
                ctrl=np.zeros(43, dtype=np.float64),
            ),
            step=lambda: None,
        )
        adapter._sonic_controller = SimpleNamespace(step=lambda tok, hands: (np.zeros(260), None))
        adapter._sonic_adapter = SimpleNamespace(apply_command=lambda cmd: None)
        fake_scorer = SimpleNamespace(
            snapshot=lambda: {
                "process_score": 72.72727272727272,
                "status": "running",
                "phases": [{"complete": True}, {"complete": True}, {"complete": False}],
            }
        )
        adapter._outcome_monitor = SimpleNamespace(
            _stage=SimpleNamespace(scorer=fake_scorer),
            _stage_error=None,
            close=lambda reason: {"status": "SUCCESS"},
        )
        adapter._terminal_closed = True
        adapter._last_terminal_result = {"status": "SUCCESS"}
        adapter._build_observation = lambda *, force_render: {
            "state": np.zeros(46, dtype=np.float32),
            "images": {"image/ego_view": np.zeros((480, 640, 3), dtype=np.uint8)},
        }

        out = adapter.step(np.zeros(78, dtype=np.float32))
        assert out.success is True
        assert out.done is True
        assert out.metrics["outcome_status"] == "SUCCESS"
        assert out.metrics["raw_stage_progress_score"] == pytest.approx(72.72727272727272)
        assert out.metrics["raw_completed_stages"] == 2
        assert out.metrics["progress_score"] == pytest.approx(100.0)
        assert out.metrics["completed_stages"] == 3
        assert out.reward == pytest.approx(1.0)
    finally:
        adapter._outcome_monitor = None
        adapter._env = None
        adapter.close()
