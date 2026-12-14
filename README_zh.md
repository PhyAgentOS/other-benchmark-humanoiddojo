# benchmark-humanoiddojo

[English](README.md)

面向 **HumanoidDojo-Main**（*HumanoidDojo: A Comprehensive Humanoid Loco-Manipulation Benchmark for Whole-Body Coordination and Long-Horizon Tasks*, [arXiv:2612.11989](https://arxiv.org/abs/2612.11989), [HumanoidDojo/HumanoidDojo-Benchmark](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark)）的 PAOS Forge 1.x Dora 评测节点（`humanoiddojo_benchmark`）。

## 核心特性

- **40 个全身移动操作（Loco-Manipulation）任务**：覆盖家庭公寓（`apartment`: `H01..H10`）、办公区（`office`: `O01..O10`）、商超零售（`retail`: `R01..R10`）与工业产线（`industrial`: `I01..I10`）四大场景，本体为 **Unitree G1（29 自由度躯干双臂双腿）+ 双 7 自由度 Dex3-1 灵巧手**，内置 `benchmark/manifests/task-numbering.json` 公开任务号到内部运行号的精确映射。
- **原汁原味双频物理与全身控制器**：
  - **500 Hz MuJoCo 3.3.1** 刚体接触动力学（`dt = 0.002s`）+ **50 Hz NVIDIA GEAR-SONIC** ONNX 全身控制器（`64` 维 SONIC 潜空间运动 token + `14` 维拇指优先双灵巧手关节目标 = **`78` 维动作契约**）。
  - 每集评测前自动执行官方规定的 2.0 秒（`100` 个控制步）不计分站姿稳定阶段（`settle`）。
- **双相机渲染后端**：
  - `render_backend: isaac` —— 常驻单卡 **Isaac Sim 5.1 RTX PathTracing** 渲染进程（通过 Unix Socket 与实时 MuJoCo 状态同步生成 `640×480` RGB 第一视角图像；支持 H200 + RTX 异构多卡服务器的单卡物理/Vulkan 隔离）。
  - `render_backend: mujoco` —— 轻量无头 **MuJoCo EGL** 离屏渲染（支持第一视角 `ego_view` 与全局第三视角 `overview`，无需安装 Isaac Sim 也可运行闭环评测与快速调试）。
- **官方双指标判分（`SR` + `PS`）**：
  - 完整挂载经 SHA-256 源码锁校验的官方 `OutcomeMonitor`（二值成功率 `SR`）与 `StageObserver`（阶段加权进度分 `Progress Score (PS)`，`0..100`，`phase-completion-v1-20261203`）。
- **Forge 1.x `benchmark.controller` 标准接口**：
  - 原生暴露 `describe`（Query）与 `run`（Session），内置 `action_dim == 78` 严格运行时校验（维度不符立即触发 `action_dim_mismatch` 终态），发送具名 `JointState`（`full46` / `joints43` / `pi05_43` / `xr1_46`），**零修改**兼容现有 PAOS `lerobot_infer >= 1.3.4` 策略节点。

## 端口与消息契约

| 方向 | Dora 端口 | Forge 消息类型 | 说明 |
| :--- | :--- | :--- | :--- |
| 输出 | `jointstate` | `forge_msgs.JointState` | 46 维（`full46`/`xr1_46`）或 43 维（`joints43`/`pi05_43`）具名关节角 + 骨盆重力方向向量 |
| 输出 | `<camera_map 键名>` | `forge_msgs.Image` | `640×480` `rgb8` 图像帧（默认 `image_0 -> ego_view`，可选 `overview_rgb -> overview`） |
| 输出 | `command` | `forge_msgs.PolicyCommand` | 回合生命周期控制（`start`、`set_instruction`、`reset_scene`、`stop`） |
| 输入 | `action` | `forge_msgs.JointCommand` | 50 Hz **78 维**动作（`motion_token_0..63` + 14 维拇指优先双 Dex3 灵巧手目标角） |
| 输入 / 输出 | `tool_in` / `tool_out` | `forge_msgs.ToolMessage` | Forge 1.x `benchmark.controller`（`describe` Query + `run` Session） |

## 快速开始

### 1. 下载并组装外部场景资产与 SONIC 控制器（约 3.5 GB）

```bash
./nodes/common/launcher.sh --prepare-resources --cache-dir ~/.PhyAgentOS/cache/humanoiddojo
# 国内网络可指定镜像端点：
./nodes/common/launcher.sh --prepare-resources --hf-endpoint https://hf-mirror.com
```

### 2. 运行单元测试与真实物理环境集成测试

```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 .venv/bin/pytest -q
```

### 3. 打包自包含 Linux `x86_64` 二进制节点归档包

```bash
python3 scripts/build_node_bundle.py --bundle-env --version 0.1.0
# 解压并执行环境与资产自检：
tar -xzf dist/humanoiddojo_benchmark-0.1.0-linux-x86_64.tar.gz -C /tmp/check_hd
/tmp/check_hd/humanoiddojo_benchmark/humanoiddojo_benchmark --check-env --require-assets
```

## 配置项说明（`config.example.yaml`）

| 字段 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `suite` | `h01` | 支持 `main40`、`apartment`、`office`、`retail`、`industrial`、`smoke4`、`h01`、`custom` 或单个公开任务号（`H01..I10`） |
| `state_preset` | `full46` | `full46`（43 关节 + 3 维重力）、`joints43`、`pi05_43` 或 `xr1_46` |
| `render_backend` | `isaac` | `isaac`（Isaac Sim 5.1 RTX 路径追踪）或 `mujoco`（无头 MuJoCo EGL 离屏渲染） |
| `render_stride` | `10` | 相机渲染步幅（以 50 Hz 控制步为单位，`10` 对应官方 5 Hz 视觉重规划频率） |
| `isaac_gpu` | `0` | Isaac Sim 5.1 绑定的物理 RTX/Vulkan GPU 序号 |
| `max_steps` | `9000` | 单集最大计分控制步数（`9000` @ 50 Hz = 官方 180 秒上限） |
| `fresh_random_init` | `false` | `false` 使用官方冻结的 20 个评测初始槽位（`initial-00..19.npz`）；`true` 进行在线随机摆放采样 |

## 许可证

Apache License 2.0。详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
