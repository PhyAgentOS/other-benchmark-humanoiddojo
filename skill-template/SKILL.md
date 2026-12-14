---
name: humanoiddojo
description: Run the HumanoidDojo whole-body humanoid loco-manipulation benchmark (Unitree G1 + dual Dex3-1 hands, MuJoCo 3.3.1 + NVIDIA GEAR-SONIC + Isaac Sim 5.1 RTX) through Forge Query/Session tools with LeRobot policies (official HumanoidLab/apartment_pi05 Pi0.5) and report benchmark-owned SR and Progress Score (PS).
metadata: {"PhyAgentOS":{"always":false,"requires":{"runtime":["humanoiddojo"]}}}
---

# HumanoidDojo Benchmark

Run bounded HumanoidDojo-Main whole-body humanoid loco-manipulation evaluation batches on the Unitree G1 (29-DoF body + dual 7-DoF Dex3-1 hands) with 500 Hz MuJoCo 3.3.1 contact physics, 50 Hz NVIDIA GEAR-SONIC ONNX whole-body control, and 5 Hz camera rendering (`Isaac Sim 5.1 RTX PathTracing` or headless `MuJoCo EGL`), reporting benchmark-owned binary Success Rate (`SR`) and stage-weighted Progress Score (`PS`, `0..100`).

Available profiles (`humanoiddojo_benchmark 0.1.0` + `lerobot_infer 1.3.4`):
- `pi05` (default): Official `HumanoidLab/apartment_pi05` (`pi05_apartment_v3_20261130.tar.gz`, 40,000-step 8-GPU batch-128 OpenPI Orbax checkpoint for `H01..H10` @ 50 Hz) automatically converted on first preparation to native LeRobot 0.7 `PI05Policy` (`43-D` `pi05_43` joint state -> `78-D` `sonic64+hands14` action, `QUANTILES` normalization, `discrete_state_input=True`, `ego_view` + 2 masked empty cameras, `chunk_size=16`, `n_action_steps=10`).

Supported suites exposed by `humanoiddojo_benchmark`:
- Domain suites: `apartment` (`H01..H10`, 10 tasks, matches `HumanoidLab/apartment_pi05`), `office` (`O01..O10`), `retail` (`R01..R10`), `industry` (`I01..I10`), `main40` (all 40 tasks)
- Horizon / diagnostic suites: `blm` (12 Basic tasks), `elm` (20 Extended tasks), `clm` (8 Compositional Long-Horizon tasks), `h01` (`H01` single-task quick verification), `smoke4` (`H01, O01, R01, I01`)

## First-run resource preparation (DSH / Forge)

DSH Forge enforces a 120 s gateway readiness timeout. On a cold machine (first download of ~3.5 GB `HumanoidLab/HumanoidDojo-Scenes` + `nvidia/GEAR-SONIC` ONNX controllers + ~11.6 GB `HumanoidLab/apartment_pi05` weights and one-time Orbax -> LeRobot 0.7 conversion), run `start.sh` once before `forge start`:

```bash
PAOS_SKILL_PROFILE=pi05 bash "${DSH_FORGE_HOME:-$HOME/.dsh/forge}/skills/humanoiddojo/start.sh"
```

Multi-GPU placement on hybrid servers (e.g. H200 + RTX PRO 6000):
- Bind simulation / rendering (`HUMANOIDDOJO_ISAAC_GPU` and `MUJOCO_EGL_DEVICE_ID`) to a Vulkan/RTX-capable GPU (e.g. `6`), or set `HUMANOIDDOJO_RENDER_BACKEND=mujoco` on hosts without Isaac Sim 5.1.
- Bind `lerobot_infer` to a separate GPU via `POLICY_CUDA_VISIBLE_DEVICES` (honored by `scripts/launch_policy.sh`).

## Tools

- `humanoiddojo.benchmark.describe`: Query (`benchmark.controller/describe`). Accepts optional `{"suite": "<suite_name>"}` and returns the live task table, `suites` whitelist, `joint_names` (`46`), `action_dim` (`78`), `camera_ids`, defaults, and limits.
- `humanoiddojo.policy`: Session (`policy.runner/serve`). Holds the resident `lerobot_infer` Pi0.5 service. Start before `humanoiddojo.benchmark.run` and stop when evaluation completes.
- `humanoiddojo.benchmark.run`: Session (`benchmark.controller/run`). Runs one bounded batch; stop takes effect at episode boundaries.

## Required order

1. Start `humanoiddojo.policy` session and wait until its phase is `running`.
2. Query `humanoiddojo.benchmark.describe` (optionally passing `suite`). Never guess task IDs, init-state IDs, or step limits.
3. Start `humanoiddojo.benchmark.run` with explicit arguments (`suite`, `task_ids`, `init_state_ids`, `num_runs`, `seed`, `max_steps`).
4. Poll status until terminal (`completed` / `failed` / `stopped`), fetch the terminal result (`success_rate` + `result_file` containing per-episode `progress_score` and `completed_stages`), and stop `humanoiddojo.policy`.

## Scoring ownership

Scoring belongs solely to `humanoiddojo_benchmark` (official `OutcomeMonitor` for binary `SR` and SHA-256-locked `StageObserver` `phase-completion-v1-20261203` for stage-weighted `Progress Score`). Never infer, average across runs, or fabricate `success_rate` or `progress_score`.
