# mujoco-studio-lab

**一句话定位**：面向具身智能高层策略与世界模型研发的 **纯仿真算法验证基座**——用 MuJoCo 封装机器人底层控制，产出标准化环境、专家数据与可复现评估链路。

> **定位边界**：本仓库是**纯算法验证仿真基座**，**不涉及底层控制**。Franka Panda 由 MuJoCo 的 mocap + weld 约束驱动（引擎内部求解 IK 与位置控制），我们只给末端目标位置；没有自写逆运动学、没有关节力矩控制、不调物理参数（摩擦 / 质量 / 阻尼均为默认量级）。专注的是**高层策略 / 世界模型算法研发**，而非机器人控制器设计。

## 演示预览

10 秒专家轨迹：机械臂从初始位置出发 → 接近立方体 → 下压接触 → 推动到红色目标圆盘（离屏渲染录制，无需 WebViewer）。

![专家推方块演示](assets/expert_push_demo.gif)

[完整 MP4](assets/expert_push_demo.mp4) · 640×480 / 24 fps

| 场景全景（`global_cam`） | 相机观测视角（`top_cam` 224×224） | 目标到达特写 |
| :---: | :---: | :---: |
| ![场景全景](assets/scene_overview.png) | ![观测视角](assets/camera_observation.png) | ![目标到达](assets/goal_reached.png) |

---

## 1. 项目简介

本仓库是「具身智能算法验证」系列的第一站：用 MuJoCo 4.0 搭建 **Franka Panda 推方块（push-cube）** 仿真任务，提供标准化 Gymnasium 接口、稠密 + 稀疏奖励、脚本化专家演示，以及可直接喂给下游训练仓库的 LeRobot v3 数据集。

**核心特性**

- **封装底层控制**：末端由 mocap 体经 weld 约束"焊接"到 Panda 手，只给末端目标位置，IK 与跟随由 MuJoCo 约束求解器完成。
- **标准 Gym 接口**：注册 `PushCube-v0`，`obs_mode` 支持 `both` / `image` / `state` 三种观测，随机种子可复现。
- **可复现数据出口**：脚本化专家生成 → LeRobot v3 导出 → 原生加载验证，40 条全成功演示、8:2 切分。
- **闭环评估链路**：ACT 训练 + 3 seeds × 10 离屏 rollout + 失败归因 + 14 组消融，全部有机器可读指标。
- **跨仓解耦**：环境以 `pushcube_envs` 可编辑安装，下游通过 `STUDIO_LAB_ROOT` 引用，不复制场景代码。

**任务定义**：把边长 0.05 m 的橙色立方体，从桌面 `(0.62, -0.12)` 推到前方 0.2 m 处的半透明红色目标圆盘（中心 `(0.82, -0.12)`，半径 0.03 m 判定成功）。

---

## 2. 🎯 核心亮点

1. **即插即用的仿真基座 + 标准化数据出口** — mocap + weld 封装 IK / 低层控制，Gymnasium 注册 `PushCube-v0`；导出 LeRobot v3 数据集 **40 episodes / 1524 帧 / fps 50**，原生 8:2 切分（train 32 / val 8），开箱即可用于模仿学习。

2. **全量训练 + 标准化闭环评估** — 4000 步 GPU 训练（≈50 epoch）验证损失 **0.281 → 0.144** 单调下降；3 seeds × 10 共 **30 次**离屏 rollout，基线成功率 **30.0%（9/30）**、平均完成步数 **36.8**、平均距离误差 **0.134 m**（成功回合 0.023 m）。

3. **失败诊断驱动的可复现消融** — 21 个失败中 **95.2%** 为「推偏 / 方向不准」；14 组消融（chunk / 学习率 / 图像增强 / 闭环重规划）**全部 ≤ 基线 30%**，且把立方体初始偏移缩窄到 ±1 cm 后仍仅 26.7%，定位瓶颈为模型方向控制能力而非初始分布难度。

---

## 3. 📁 仓库结构

```
mujoco-studio-lab/
├── envs/
│   ├── push_cube_env.py          # Gymnasium 环境（观测/动作/奖励/终止/步进）
│   ├── lerobot_push_cube_env.py  # LeRobot 兼容封装 + 注册 + 反归一化
│   └── test_env.py / test_reward.py
├── assets/
│   ├── franka/                   # 官方 Panda 模型 + panda_mocap.xml
│   ├── scenes/push_cube.xml      # 任务场景（mocap+weld + 立方体 + 目标 + 双相机）
│   ├── expert_push_demo.mp4/.gif # 10 秒专家演示（本页顶部）
│   ├── scene_overview.png        # 场景全景截图
│   ├── camera_observation.png    # 相机观测视角截图
│   ├── goal_reached.png          # 目标到达特写
│   ├── results_overview.png      # 评估与消融结果图（由真实 JSON 生成）
│   └── eval_dual_view.mp4        # 随机策略双视角评估视频
├── scripts/
│   ├── collect_demos.py          # 专家演示生成 + LeRobot 导出 + 验证
│   ├── train_act_push_cube.py    # ACT 冒烟训练入口
│   ├── eval_act.py               # 标准化闭环评估
│   ├── analyze_failures.py       # 失败归因
│   ├── ablation_pipeline.py      # 14 组消融
│   ├── record_expert_video.py    # 离屏录制演示视频与截图
│   ├── plot_readme_chart.py      # 由真实指标生成本页结果图
│   └── start_*.sh                # 一键启动脚本
├── configs/                      # default / act_push_cube / act_full_train / act_baseline
├── data/push_cube_demos/         # LeRobot v3 数据集（40 ep / 1524 帧）
├── docs/                         # env / scene / task / integration 与四份实验报告
├── tests/                        # pytest 环境接口测试
├── train.py / eval.py / demo.py  # 配置驱动一键入口
└── README.md
```

---

## 4. 🚀 快速开始

### 4.1 环境安装

开发与验收在容器 `wzh-ai`（Ubuntu 22.04 + NVIDIA RTX A6000）内完成。**可视化用 `mujoco` 环境，LeRobot 数据处理用 `lerobot` 环境**（两者分开）。

| 包 | 验收版本 | 用途 |
| --- | --- | --- |
| Python | 3.12.16 | 运行时 |
| `mujoco` | 4.0.1 | 物理仿真 + 离屏渲染 |
| `gymnasium` | 1.4.0 | 标准 Env / spaces 接口 |
| `numpy` | 2.5.5 | 数组与轨迹计算 |
| `pillow` | 13.0.0 | 图像处理 |
| `opencv-python-headless` | 5.0.0 | 图像 / 视频工具 |
| `pyarrow` | 26.0.1 | LeRobot parquet 读写 |
| `h5py` | 3.16.0 | HDF5 工具 |
| `ffmpeg`（系统） | 4.4.2 | 演示视频 / GIF 编码 |

```bash
source /opt/miniconda3/etc/profile.d/conda.sh
conda create -n mujoco python=3.12 -y && conda activate mujoco
pip install -r requirements.txt
python -c "import mujoco; print(mujoco.__version__)"   # 4.0.1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless   # 无头渲染必需
```

LeRobot 环境为 0.7.0，另需 `av==15.1.0`（av 19 与 lerobot 0.7 不兼容）。

### 4.2 一键运行（配置驱动）

依赖清单见 `requirements.txt` / `environment.yml`，默认参数见 `configs/default.yaml` 与 `configs/README.md`。

```bash
python train.py --dry-run
python eval.py --set eval.args.checkpoint=<checkpoint 绝对路径>
python demo.py --dry-run
```

`--set` 覆盖任意点分路径参数，`--config` 切换整份配置；`paths` 段支持环境变量覆盖。以下分步命令供需要细粒度控制时使用。

### 4.3 分步复现

```bash
# 场景可视化 / 自检
./scripts/start_push.sh                    # WebViewer，端口 8083
python envs/test_env.py                    # 50 步随机交互，打印观测形状与奖励
python scripts/verify_standard_env.py      # 打印 ALL STANDARD ENV CHECKS PASSED

# 数据采集（mujoco 环境生成 → lerobot 环境导出）
python scripts/collect_demos.py gen --episodes 40
conda activate lerobot
python scripts/collect_demos.py export --raw data/raw_demos.npz --out data/push_cube_demos
python scripts/collect_demos.py verify --root data/push_cube_demos    # VERIFY OK

# 全量训练 + 评估（lerobot 环境）
python scripts/train_act_push_cube.py --config_path=configs/act_full_train.yaml
python scripts/eval_act.py --checkpoint <ckpt>/004000 --seeds 100 200 300 --episodes-per-seed 10
python scripts/analyze_failures.py
python scripts/ablation_pipeline.py
```

一键全链路压测：`python scripts/stress_test.py`（输出 JSON，末尾 `PASS=true` 即通过；无本地数据时自动生成小批专家数据）。

### 4.4 环境接口定义

**观测空间**（由 `obs_mode` 决定，默认 `spaces.Dict`）

| 键 | 类型 / 形状 | 说明 |
| --- | --- | --- |
| `image` | `Box(0,255,(224,224,3),uint8)` | 固定相机 `top_cam` 的 RGB 观测（正下方俯视，fovy=50°，覆盖末端 + 立方体 + 目标） |
| `state` | `Box(13,),float32` | 7 个臂关节角 + 立方体 xyz + 目标 xyz |

`obs_mode="image"` 仅返回图像；`obs_mode="state"` 直接返回 `(13,)` 数组；`render_mode` 支持 `rgb_array` 与 `human`（无头服务器安全降级为 no-op）。

**动作空间**（`Box(4,),float32`）：`a = [dx, dy, dz, gripper]`

- `a[:3]`：末端 **xyz 平移增量**，每轴限幅 `±0.02 m`；`step()` 内加到 mocap 目标位置，并 clip 到工作空间盒 `x∈[0.10,0.85], y∈[-0.25,0.25], z∈[0.82,1.15]`。
- `a[3]`：夹爪开合 `0..1`，**接口预留**（推物任务保持闭合，暂不驱动）。
- 全程 **不触碰关节力矩**，IK 由 weld 约束内部完成。

**奖励函数**：`reward = r_shaping + r_ee + r_time + r_sparse + r_fail`

| 分量 | 公式 | 系数 |
| --- | --- | --- |
| 稠密·距离整形 | `-K_DIST · (dist_t − dist_{t−1})`（靠近为正） | `K_DIST=10` |
| 稠密·末端引导 | `-K_EE · ‖ee − cube‖` | `K_EE=0.1` |
| 时间惩罚 | `-0.01` / 步 | `TIME_PENALTY=0.01` |
| 稀疏·成功 | 立方体中心距目标 `< 0.03 m` → `+10`，回合终止 | `SUCCESS_BONUS=10` |
| 失败惩罚 | 立方体掉出桌面 → `-1`，回合终止 | `FAIL_PENALTY=-1` |

`dist` 为立方体中心到目标的 xy 平面距离。`terminated`：成功或失败；`truncated`：`max_episode_steps=50`（frame_skip=10，物理步长 2 ms → 每步 20 ms）。奖励是 `_prev_dist` 的纯函数，`envs/test_reward.py` 可直接注入关键状态单测。

### 4.5 数据集格式

LeRobot v3 数据位于 `data/push_cube_demos/`（40 ep / 1524 帧 / fps 50）：

```
data/push_cube_demos/
├── data/chunk-000/file-000.parquet       # 逐帧 state / action / timestamp / *_index
├── videos/observation.images.main/chunk-000/file-000.mp4   # 224×224 视觉观测
└── meta/  info.json / features.json / stats.json / tasks.parquet / episodes/
```

| 字段 | dtype / shape | 说明 |
| --- | --- | --- |
| `observation.images.main` | video `(224,224,3)` | `top_cam` 视觉观测（AV1 视频） |
| `observation.state` | float32 `(13,)` | 7 关节角 + 立方体 xyz + 目标 xyz |
| `action` | float32 `(4,)` | `[dx,dy,dz,gripper]` |
| `timestamp` | float32 `(1,)` | 回合内相对时间 |

原生 8:2 切分：`splits = {"train": "0:32", "val": "32:40"}`。验证脚本 `scripts/verify_dataset.py` 打印 `VERIFY DATASET OK` 并产出 `assets/dataset_sample.png`。

### 4.6 LeRobot 兼容封装

`envs/lerobot_push_cube_env.py` 将 `PushCubeEnv` 封装为 LeRobot 兼容环境：观测键 `observation.images.main` / `observation.state` 与数据集 100% 对齐；`step` 按 `stats.json` 反归一化动作；以 `push_cube` 注册进 `EnvConfig`。可用官方 `lerobot.scripts.lerobot_eval.rollout` 做训练中评估（已验证跑满 50 步、渲染 51 帧）。

---

## 5. 📊 实验结果

![评估与消融结果](assets/results_overview.png)

*图：14 组消融闭环成功率与基线核心指标，数据来自 `data/ablation_results.json` 与 `data/eval_act_metrics.json`，由 `scripts/plot_readme_chart.py` 生成。*

**基线核心指标**（checkpoint `act_push_cube_full/004000`，3 seeds × 10 = 30 次离屏 rollout）

| 指标 | 数值 | 评测口径 |
| --- | --- | --- |
| 任务成功率 | **30.0%（9/30）** | 立方体进入目标半径 3 cm |
| 平均完成步数（成功回合） | 36.8 | 成功回合步数均值 |
| 平均距离误差 | 0.134 m | 回合末立方体到目标距离 |
| 成功回合距离误差 | 0.023 m | 仅成功回合 |
| 平均总奖励 | +2.91 | 回合累计奖励 |
| 按种子 | seed100 60% / seed200 30% / seed300 0% | 每 seed 10 次 |

**消融结论**（14 组，全部 ≤ 基线 30%）

| 维度 | 取值 → 成功率 |
| --- | --- |
| chunk 长度 | 8 → 10% · 12 → 16.7% · 16 → 3.3% |
| 学习率 | 1e-4 → 16.7% · 3e-4 → 26.7% · 5e-4 → 23.3% |
| 图像增强 | 距离误差 0.192 → 0.148 m，但 4000 步完整训练后成功率反降至 13.3% |
| 闭环重规划（nas 1/4/10） | 20% / 13.3% / 16.7% |

**失败归因与边界**：21 个失败中 95.2% 是推偏 / 方向不准，EE 已接近立方体 8.3 cm——感知 / 接近不是瓶颈；立方体初始偏移缩窄到 ±1 cm 后成功率仍仅 26.7%，确认瓶颈是模型方向控制能力。30% 是当前数据规模（40 条）+ 模型容量下的真实上限；继续提升需要质变（数据量级、动作表征 / 闭环控制、更强策略）。

> 另有独立训练产物 `act_push_cube_final/004000` 的评估记录为 13.3%（见 `data/eval_final_metrics.json`），来自不同 checkpoint；本页基准统一采用训练报告中的 `act_push_cube_full`，两套原始 JSON 均已入库可查。

详细报告：[训练与评估](docs/TRAINING_EVAL_REPORT.md) · [失败分析](docs/FAILURE_ANALYSIS_REPORT.md) · [调优实验](docs/TUNING_REPORT.md) · [环境搭建](docs/env.md) · [场景设计](docs/scene.md) · [任务设计](docs/task.md) · [集成验证](docs/integration.md)

---

## 6. 🔗 关联项目

| 关系 | 仓库 | 说明 |
| --- | --- | --- |
| **下游（模仿 / 强化学习）** | [embodied-policy-zoo](https://github.com/wzh0310/embodied-policy-zoo) | **本环境可直接用于 embodied-policy-zoo 的模仿学习 / 强化学习训练**；消费本仓导出的环境与专家数据，做 ACT / BC / PPO / IQL / DT 训练与横向对比 |
| 下游（世界模型 / VLA） | [vla-world-model-lab](https://github.com/wzh0310/vla-world-model-lab) | 用本任务的离线轨迹验证 RSSM 世界模型、想象策略与 OpenVLA 推理闭环 |
| 汇总 | [embodied-portfolio](https://github.com/wzh0310/embodied-portfolio) | 作品集主页、技术博客、面试速答卡，串联上述仓库 |

---

### 6.1 技术链路（四仓闭环）

四仓围绕**同一主线：面向桌面操作的具身智能算法研究**。以 MuJoCo `PushCube-v0`（Panda 推立方体到红色目标圆盘）为统一任务载体，纯仿真算法验证，不涉及底层控制或实机部署。统一技术链路如下（点击仓库名跳转）：

```
mujoco-studio-lab（环境与数据） → embodied-policy-zoo（策略学习） → vla-world-model-lab（世界模型 / VLA） → embodied-portfolio（汇总展示）
```

| 环节 | 仓库 | 在本链路中的职责 |
|---|---|---|
| ① 环境与数据 | [mujoco-studio-lab](https://github.com/wzh0310/mujoco-studio-lab) | MJCF 场景、`PushCube-v0` Gym/LeRobot 环境、专家轨迹采集、224×224 观测与奖励定义 |
| ② 策略学习 | [embodied-policy-zoo](https://github.com/wzh0310/embodied-policy-zoo) | 消费 ① 的环境与数据，统一实现 BC / ACT / PPO / IQL / DT，做评估、消融与泛化基准 |
| ③ 世界模型 / VLA | [vla-world-model-lab](https://github.com/wzh0310/vla-world-model-lab) | 复用 ① 的轨迹与 ② 的对比口径，做 RSSM 动力学、想象策略、语言条件化与 OpenVLA LoRA 微调 |
| ④ 汇总展示 | [embodied-portfolio](https://github.com/wzh0310/embodied-portfolio) | 汇总前三仓的结果、图表与演示，作为 GitHub Pages 主页 / 博客 / 面试素材入口 |

**统一术语口径**（四仓一致，避免同概念异名）：任务统一称 `PushCube`（推立方体到红色目标区）；Gym 环境 ID 统一为 `PushCube-v0`，LeRobot 命名空间为 `gym_push_cube/PushCube-v0`；观测为 `image` 224×224×3 uint8 与 `state` 13 维；动作为 `[dx,dy,dz,gripper]` 4 维末端增量；成功判据统一为立方体中心距目标 **< 0.03 m**；环境依赖分别用 `mujoco`（采集）、`lerobot`（策略）、`vla`（世界模型 / VLA）三个 conda 环境，兄弟仓库路径统一由 `STUDIO_LAB_ROOT` 推导。

## 7. 📝 参考文献 / 致谢

- Todorov et al. **MuJoCo: A physics engine for model-based control**, IROS 2012 — 物理仿真引擎；[官方文档](https://mujoco.readthedocs.io/)。
- Farama Foundation. **Gymnasium** — 标准环境 / 空间接口；[仓库](https://github.com/Farama-Foundation/Gymnasium)。
- Hugging Face. **LeRobot** — 数据集格式与 ACT 训练框架；[仓库](https://github.com/huggingface/lerobot)。
- Zhao et al. **Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT)**, RSS 2023, [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)。
- Franka Emika **Panda** 官方模型资产置于 `assets/franka/`。

致谢：全部实验在容器 `wzh-ai` 内完成，使用 NVIDIA RTX A6000 GPU；数据与指标均来自真实运行，原始 JSON 与报告已在仓库内可查。
