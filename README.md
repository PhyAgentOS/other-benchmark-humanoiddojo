# benchmark-humanoiddojo

[中文说明](README_zh.md)

PAOS Forge 1.x Dora Benchmark Node (`humanoiddojo_benchmark`) for **HumanoidDojo-Main** (*HumanoidDojo: A Comprehensive Humanoid Loco-Manipulation Benchmark for Whole-Body Coordination and Long-Horizon Tasks*, [arXiv:2612.11989](https://arxiv.org/abs/2612.11989), [HumanoidDojo/HumanoidDojo-Benchmark](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark)).

## Features

- **40 Whole-Body Loco-Manipulation Tasks** across 4 domains (`apartment` `H01..H10`, `office` `O01..O10`, `retail` `R01..R10`, `industrial` `I01..I10`) on the **Unitree G1 (29-DoF) + dual 7-DoF Dex3-1 hands**, with automatic public-to-runtime task ID translation (`benchmark/manifests/task-numbering.json`).
- **Authentic Dual-Engine Physics & Whole-Body Control**:
  - **500 Hz MuJoCo 3.3.1** rigid-body contact dynamics (`dt = 0.002s`) + **50 Hz NVIDIA GEAR-SONIC** ONNX whole-body controller (`64-D` SONIC motion token + `14-D` thumb-first Dex3-1 hand targets = **`78-D` action contract**).
  - Automatic 2.0-second (`100` control ticks) excluded stance settling before each scored episode.
- **Dual Camera Rendering Backends**:
  - `render_backend: isaac` — Persistent single-GPU **Isaac Sim 5.1 RTX PathTracing** (`640×480` RGB `ego_view`, synced via Unix socket to live MuJoCo state; supports hybrid H200 + RTX servers via `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `--physics-gpu 0`).
  - `render_backend: mujoco` — Fast headless **MuJoCo EGL** offscreen rendering (`ego_view` + optional `overview` camera) requiring zero Omniverse dependency.
- **Official Binary & Stage-Weighted Scoring**:
  - Runs HumanoidDojo's SHA-256-locked `OutcomeMonitor` (`SR`, binary success rate) and `StageObserver` (`PS`, stage-weighted Progress Score `0..100`, `phase-completion-v1-20261203`).
- **Forge 1.x `benchmark.controller` Endpoint**:
  - `describe` (Query) and `run` (Session) with strict `action_dim == 78` runtime validation (`action_dim_mismatch` fast failure) and named `JointState` (`full46`, `joints43`, `pi05_43`, `xr1_46`) directly compatible with unmodified `lerobot_infer >= 1.3.4`.

## Architecture & Port Contract

| Direction | Dora Port | Forge Message | Description |
| :--- | :--- | :--- | :--- |
| Output | `jointstate` | `forge_msgs.JointState` | 46-D (`full46`/`xr1_46`) or 43-D (`joints43`/`pi05_43`) named joint positions + pelvis gravity vector |
| Output | `<camera_map key>` | `forge_msgs.Image` | `640×480` `rgb8` frame (`image_0 -> ego_view`, optional `overview_rgb -> overview`) |
| Output | `command` | `forge_msgs.PolicyCommand` | Episode lifecycle (`start`, `set_instruction`, `reset_scene`, `stop`) |
| Input | `action` | `forge_msgs.JointCommand` | **78-D** action (`motion_token_0..63` + 14 thumb-first Dex3 hand joints) at 50 Hz |
| Input / Output | `tool_in` / `tool_out` | `forge_msgs.ToolMessage` | Forge 1.x `benchmark.controller` (`describe` Query + `run` Session) |

## Quick Start

### 1. Prepare External Scene & Controller Assets (~3.5 GB download)

```bash
./nodes/common/launcher.sh --prepare-resources --cache-dir ~/.PhyAgentOS/cache/humanoiddojo
# In mainland China mirrors:
./nodes/common/launcher.sh --prepare-resources --hf-endpoint https://hf-mirror.com
```

### 2. Run Unit & Live Simulator Tests

```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 .venv/bin/pytest -q
```

### 3. Build Self-Contained Linux `x86_64` Binary Node Bundle

```bash
python3 scripts/build_node_bundle.py --bundle-env --version 0.1.0
# Verify extracted archive:
tar -xzf dist/humanoiddojo_benchmark-0.1.0-linux-x86_64.tar.gz -C /tmp/check_hd
/tmp/check_hd/humanoiddojo_benchmark/humanoiddojo_benchmark --check-env --require-assets
```

## Configuration (`config.example.yaml`)

| Field | Default | Description |
| :--- | :--- | :--- |
| `suite` | `h01` | `main40`, `apartment`, `office`, `retail`, `industrial`, `smoke4`, `h01`, `custom`, or single public task ID (`H01..I10`) |
| `state_preset` | `full46` | `full46` (43 joints + 3D gravity), `joints43`, `pi05_43`, or `xr1_46` |
| `render_backend` | `isaac` | `isaac` (Isaac Sim 5.1 RTX PathTracing) or `mujoco` (headless MuJoCo EGL) |
| `render_stride` | `10` | Camera render cadence in 50 Hz control steps (`10` = 5 Hz camera / replanning) |
| `isaac_gpu` | `0` | Physical RTX/Vulkan GPU index for Isaac Sim 5.1 |
| `max_steps` | `9000` | Scored control steps per episode (`9000` @ 50 Hz = 180s official timeout) |
| `fresh_random_init` | `false` | `false` uses the 20 frozen evaluation slots (`initial-00..19.npz`); `true` samples fresh spatial placements |

## License

Apache License 2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
