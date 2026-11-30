# mujoco-studio-lab

**里程碑（v0.0.1-scene-ready）：Franka Panda 推方块任务的纯仿真验证环境 + LeRobot 格式专家演示数据。**

> ⚠️ 定位：**纯算法验证仿真环境，不涉及底层控制**。机械臂由 MuJoCo 的 mocap + weld 约束驱动（内部求解 IK 与位置控制），我们只给末端目标位置；没有自写逆运动学、没有关节力矩控制、不调物理参数（摩擦/质量/阻尼均为默认量级）。后续将在此环境上对接 LeRobot 做模仿学习训练。

---

## 演示预览

10 秒专家轨迹：机械臂从初始位置出发，接近立方体 → 下压接触 → 推动到红色目标圆盘（离屏渲染录制，无需 WebViewer）。

![专家推方块演示](assets/expert_push_demo.gif)

[完整 10 秒视频（MP4）](assets/expert_push_demo.mp4) · 640×480 / 24 fps

| 场景全景 (`global_cam`) | 相机观测视角 (`top_cam` 224×224) | 目标到达特写 |
| :---: | :---: | :---: |
| ![全景](assets/scene_overview.png) | ![观测](assets/camera_observation.png) | ![到达](assets/goal_reached.png) |

---

## 1. 项目简介

本仓库是「具身智能算法验证」系列的第一站：用 MuJoCo 4.0 搭建一个 **Franka Panda 推方块（push-cube）** 仿真任务，并提供标准化 Gymnasium 接口、稠密+稀疏奖励、脚本化专家演示，以及可直接喂给 LeRobot 的演示数据集。

- **任务**：把边长 0.05 m 的橙色立方体，从桌面 `(0.62, -0.12)` 推到前方 0.2 m 处的半透明红色目标圆盘（中心 `(0.82, -0.12)`，半径 0.03 m 判定成功）。
- **控制抽象**：末端由一个 mocap 体通过 weld 约束"焊接"到 Panda 的手，只需移动 mocap 目标点，MuJoCo 约束求解器自动完成 IK 与跟随——**我们不写控制器**。
- **下游用途**：产出的 LeRobot v3 数据集是下游模仿学习（BC / diffusion policy）训练的输入。

仓库还保留了第一天的 WebViewer 串流 demo（见 [docs/env.md](docs/env.md)），以及从场景骨架到数据集的完整开发记录（[docs/](docs/)）。

---

## 2. 环境依赖

开发和验收全部在一台 Docker 容器 `wzh-ai` 内完成（Ubuntu 22.04 + NVIDIA RTX A6000，CUDA 驱动 550）。**已存在 `mujoco` conda 环境**（Python 3.12），本项目只需要在此基础上补装下列包：

| 包 | 版本（验收值） | 用途 |
| --- | --- | --- |
| `mujoco` | 4.0.1 | 物理仿真 + 离屏渲染（`mujoco.Renderer`） |
| `gymnasium` | 1.4.0 | 标准化 Env / spaces 接口 |
| `numpy` | 2.5.5 | 数组与轨迹计算 |
| `pillow` | 13.0.0 | 图像处理 |
| `opencv-python-headless` | 5.0.0 | 图像/视频工具（无 GUI 依赖） |
| `pyarrow` | 26.0.1 | LeRobot parquet 读写 |
| `h5py` | 3.16.0 | HDF5 工具 |
| `ffmpeg`（系统） | 4.4.2 | 演示视频/GIF 编码 |

> **可视化用 `mujoco` 环境，LeRobot 数据处理用 `lerobot` 环境**（两者分开）。LeRobot 环境为 0.7.0，另需 `av==15.1.0`（av 19 与 lerobot 0.7 不兼容）。

一次性搭建（容器内）：

```bash
source /opt/miniconda3/etc/profile.d/conda.sh
conda create -n mujoco python=3.12 -y && conda activate mujoco
pip install mujoco gymnasium pillow opencv-python-headless pyarrow h5py
python -c "import mujoco; print(mujoco.__version__)"   # 4.0.1
```

无头渲染必须设置环境变量（后续每条命令都要）：

```bash
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
```

---

## 3. 快速上手

**一键入口（配置驱动）**：依赖文件见根目录 `requirements.txt` / `environment.yml`
（对应 `mujoco` 环境），默认参数见 `configs/default.yaml` 与 `configs/README.md`。

```bash
python train.py --dry-run
python eval.py --set eval.args.checkpoint=<checkpoint 绝对路径>
python demo.py --dry-run
```

`--set` 可覆盖任意点分路径参数，`--config` 可切换整份配置；`paths` 段支持环境变量覆盖。
以下为原有分步命令，供需要细粒度控制时使用：


以下命令均在**容器内的仓库根目录**执行，且已激活 `mujoco` 环境并设置好上面的 EGL 变量。

### 步骤 1：场景可视化（WebViewer）

```bash
./scripts/start_push.sh          # 加载 assets/scenes/push_cube.xml，端口 8083
```

浏览器打开提示的地址（容器内端口需 SSH 隧道转发到 localhost，见 [docs/env.md](docs/env.md)），即可看到 Panda + 桌面 + 立方体 + 红色目标盘，并观察自动推物动画循环。

或做无浏览器的离屏渲染自检（不需要 WebViewer）：

```bash
python envs/test_env.py          # 50 步随机交互，打印观测形状与奖励
```

### 步骤 2：随机交互（Gymnasium 环境）

```bash
python - <<'PY'
from envs.push_cube_env import PushCubeEnv
env = PushCubeEnv()
obs, info = env.reset(seed=0)
print('image', obs['image'].shape, 'state', obs['state'].shape)
ret = 0
for _ in range(50):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    ret += r
    if term or trunc:
        break
print('return', round(ret, 3), 'steps', info['steps'])
env.close()
PY
```

预期：`image=(224,224,3) uint8`、`state=(13,) float32`，50 步内无报错。

### 步骤 2b：标准化注册与观测切换（推荐）

环境已注册到 Gymnasium 全局表，可编辑安装后一行创建：

```bash
pip install -e .            # 把本仓库 envs/ 装为 pushcube_envs（两仓解耦）
python - <<'PY'
import gymnasium as gym
import pushcube_envs         # 触发 PushCube-v0 注册
env = gym.make("PushCube-v0")
obs, info = env.reset(seed=0)
env.close()
PY
```

`obs_mode` 三种观测模式按需切换（默认 `both` 保持训练链路不变）：

| `obs_mode` | 返回观测 | 用途 |
| --- | --- | --- |
| `both`（默认） | `Dict{image,state}` | LeRobot 训练 / 评估（兼容既有链路） |
| `image` | `(224,224,3) uint8` | 纯视觉消融 |
| `state` | `(13,) float32` | 低维状态消融 / 快速调试 |

`render_mode` 支持 `rgb_array`（返回 RGB 帧）与 `human`（有显示器时弹出 PIL 窗口，
无头服务器安全降级为 no-op）。`seed()` 显式可复现。验收脚本：

```bash
python scripts/verify_standard_env.py   # 打印 ALL STANDARD ENV CHECKS PASSED
```

### 步骤 3：数据采集（生成专家演示 → 导出 LeRobot）

```bash
# mujoco 环境：脚本化专家推物，渲染 224×224 观测，产出 data/raw_demos.npz
python scripts/collect_demos.py gen --episodes 10 --select 5

# 切到 lerobot 环境：导出为 LeRobot v3 数据集
conda activate lerobot
python scripts/collect_demos.py export --raw data/raw_demos.npz --out data/push_cube_demos
python scripts/collect_demos.py verify --root data/push_cube_demos   # 打印 VERIFY OK
```

预期：5 episodes / 183 frames / fps=50，末尾打印 `VERIFY OK`。

一键全链路压测（mujoco 环境）：

```bash
python scripts/stress_test.py     # 输出 JSON，末尾 PASS=true 即通过
```

> 压测自包含：克隆后可直接运行。若本地没有 `data/raw_demos.npz`（已被 gitignore），脚本会自动生成一小批专家数据用于时序对齐校验；A 段（无崩溃/NaN/黑帧）与 C 段（重置稳定性）为硬性指标。

重录本页顶部的 10 秒演示视频与截图：

```bash
python scripts/record_expert_video.py
```

---

## 4. 接口说明

### 4.1 观测空间 `observation_space`（由 `obs_mode` 决定，默认 `spaces.Dict`）

| 键 | 类型 / 形状 | 说明 |
| --- | --- | --- |
| `image` | `Box(0,255,(224,224,3),uint8)` | 固定相机 `top_cam` 的 RGB 观测（正下方俯视，fovy=50°，完整覆盖末端+立方体+目标），核心视觉输入 |
| `state` | `Box(13,),float32` | `[7 个臂关节角] + [cube_x,cube_y,cube_z] + [target_x,target_y,target_z]` |

> `obs_mode="image"` 时观测仅含 `image` 键；`obs_mode="state"` 时观测直接为 `(13,)` 数组。

### 4.2 动作空间 `action_space`（`Box(4,),float32`）

```
a = [dx, dy, dz, gripper]
```

- `a[:3]`：末端 **xyz 平移增量**，每轴限幅 `±0.02 m`；`step()` 内把它加到 mocap 目标位置，并 clip 到可达工作空间盒 `x∈[0.10,0.85], y∈[-0.25,0.25], z∈[0.82,1.15]`。
- `a[3]`：夹爪开合 `0..1`，**接口预留**（推物任务保持闭合，暂不驱动）。
- 全程 **不触碰关节力矩**，IK 由 weld 约束内部完成。

### 4.3 奖励函数（稠密引导 + 稀疏最终）

`reward = r_shaping + r_ee + r_time + r_sparse + r_fail`

| 分量 | 公式 | 系数 |
| --- | --- | --- |
| 稠密·距离整形 | `-K_DIST · (dist_t − dist_{t−1})`（势能差分，靠近为正） | `K_DIST=10` |
| 稠密·末端引导 | `-K_EE · ‖ee − cube‖`（弱引导，防本末倒置） | `K_EE=0.1` |
| 时间惩罚 | `-0.01` / 步 | `TIME_PENALTY=0.01` |
| 稀疏·成功 | 立方体中心距目标 `< 0.03 m` → `+10`，回合终止 | `SUCCESS_BONUS=10` |
| 失败惩罚 | 立方体掉出桌面 → `-1`，回合终止 | `FAIL_PENALTY=-1` |

- `dist`：立方体中心到目标的 **xy 平面距离**。
- `terminated`：成功（dist<0.03）或失败（立方体 z 低于桌面顶 0.03 m，或 xy 越出桌面范围）。
- `truncated`：`max_episode_steps=50`（frame_skip=10，物理步长 2 ms → 每步 20 ms）且未触发 terminated。

奖励函数写成当前状态与 `_prev_dist` 的纯函数，`envs/test_reward.py`（16 项断言）可直接注入关键状态单测。

---

## 5. 数据集格式

演示数据以 **LeRobot v3** 格式存放于 `data/push_cube_demos/`（5 episodes / 183 frames / fps=50）：

```
data/push_cube_demos/
├── data/chunk-000/file-000.parquet       # 逐帧: state / action / timestamp / *_index
├── videos/observation.images.main/
│   └── chunk-000/file-000.mp4            # 224×224 AV1 视频（每帧图像）
└── meta/
    ├── info.json                         # 元信息 / features / 8:2 切分
    ├── features.json                     # 观测/动作空间的独立可读定义
    ├── stats.json                        # 各字段 mean/std/min/max（训练归一化）
    ├── tasks.parquet                     # 任务描述表
    └── episodes/chunk-000/file-000.parquet
```

字段（`meta/info.json` 的 `features`）：

| 字段 | dtype / shape | 说明 |
| --- | --- | --- |
| `observation.images.main` | video `(224,224,3)` | `top_cam` 视觉观测，存为 AV1 视频 |
| `observation.state` | float32 `(13,)` | 7 关节角 + 立方体 xyz + 目标 xyz |
| `action` | float32 `(4,)` | `[dx,dy,dz,gripper]` |
| `timestamp` | float32 `(1,)` | 回合内相对时间（0, 0.02, 0.04 …） |
| `frame_index` / `episode_index` / `index` / `task_index` | int64 `(1,)` | 帧/回合/全局/任务索引 |

读取（lerobot 环境）：

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('push_cube_expert', root='data/push_cube_demos', video_backend='pyav')
print(ds.num_episodes, ds.num_frames, ds.fps)   # 5 183 50
sample = ds[0]                                  # image (3,224,224) / action (4,) / state (13,)
```

**8:2 训练/验证切分**（LeRobot 原生 `splits`，基于 episode 连续编号）：`info.json` 的
`splits = {"train": "0:4", "val": "4:5"}` → train 4 episodes / 146 帧（79.8%），
val 1 episode / 37 帧（20.2%），分布一致。用原生 `episodes` 参数加载子集：

```python
tr = LeRobotDataset('push_cube_expert', root='data/push_cube_demos', video_backend='pyav', episodes=[0,1,2,3])
va = LeRobotDataset('push_cube_expert', root='data/push_cube_demos', video_backend='pyav', episodes=[4])
```

一键验证原生加载（打印长度/episode 数、batch shape/dtype、随机帧时空对齐图、动作归一化）：

```bash
python scripts/prepare_dataset.py    # 生成 features.json、重算 stats.json、设置 8:2 splits
python scripts/verify_dataset.py     # 打印 VERIFY DATASET OK，产出 assets/dataset_sample.png
```

> 原始中间产物 `data/raw_demos.npz` 已被 `.gitignore` 忽略，不入库；入库的是标准化的 `data/push_cube_demos/`。

---

## 6. 自定义环境接入 LeRobot（训练中自动评估）

把 `PushCubeEnv` 封装为 LeRobot 兼容环境，可被原生加载用于 rollout / 训练中评估。

> **版本说明**：本项目 LeRobot 为 v0.7.0（2026 定制版）。该版本**没有 `BaseEnv` 基类**，环境本体是标准 `gymnasium.Env`；「注册表」实际是 `EnvConfig.register_subclass` + `gym.register`。实现按真实 API 落地。

**封装内容**（`envs/lerobot_push_cube_env.py`）：
- `PushCubeEnvWrapper`（继承 `gym.Env`）实现四方法：`reset()` / `step(action)` / `render()` / `close()`。
- **观测键与数据集 100% 对齐**：`observation.images.main`（uint8 224×224×3）、`observation.state`（float32 13）；由 `canonical_observation` 把底层的 `pixels` / `agent_pos` 映射而来。
- **动作反归一化**：`step` 接收归一化 4 维动作，按 `data/push_cube_demos/meta/stats.json` 的 mean/std 还原为原始动作后再驱动 mocap+weld；gripper 常量维已防除零。
- **注册**：gym id `gym_push_cube/PushCube-v0`（直用）+ `gym_push_cube_raw/PushCube-v0`（供 LeRobot gym 集成）；`PushCubeEnvConfig` 以 `push_cube` 注册进 `EnvConfig`，可用 `--env.type=push_cube` 选择。

**前置**：`lerobot` 环境需补装 mujoco（环境底层依赖）：`pip install mujoco==4.0.1`。

**单步验证**（lerobot 环境，随机 10 步 + 原生 `make_env`）：
```bash
conda activate lerobot
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
python scripts/test_lerobot_push_cube.py    # 打印 TEST LEROBOT PUSH CUBE: PASS
```

**完整回合 rollout**（官方 `lerobot.scripts.lerobot_eval.rollout` + 随机策略，产出评估视频）：
```bash
python scripts/rollout_lerobot_push_cube.py
# -> assets/eval_random_rollout.mp4（评估视频）
# -> data/eval_rollout_metrics.json（steps / reward / success）
```

验证结果：descriptor 正确暴露 `observation.images.main` / `observation.state` 与 4 维动作；rollout 完整跑满 50 步、渲染 51 帧，链路正常。随机策略成功率低属预期（仅验证评估链路，非策略性能）。

### 6.1 ACT 冒烟训练入口

本仓库提供 wrapper + 配置，可直接用 LeRobot 的 ACT 策略对本数据集做训练（**在 `lerobot` 环境**，需先装 `accelerate`）：

```bash
python scripts/train_act_push_cube.py --config_path=configs/act_push_cube.yaml
# 100 步 / batch 8 / CPU；step 50、100 触发闭环评估并生成视频
# 一键脚本与踩坑记录见兄弟仓库 embodied-policy-zoo（scripts/train_act_push_cube.sh / docs/ACT_TRAINING_NOTES.md）
```

wrapper 会先 import `envs/lerobot_push_cube_env` 完成 `push_cube` 注册，再进入官方训练入口；
`output_dir` 须不存在。冒烟实测 loss `1.78→0.53`（4.37 epoch），checkpoint 与评估视频正常产出。

**基线配置与效率优化**：`configs/act_baseline.yaml` 是 10 epoch 基线配置，启用了经实测验证的
数据缓存（`persistent_workers=true` + 4 worker + prefetch=4，实测 data_s 从 1.8s 降至 0.01s）。
AMP 在本容器 CPU 上实测慢 3.4×，故保持关闭；GPU 场景可用 `--accelerator.mixed_precision=bf16`。
基线结果（loss 曲线 / 成功率 / 评估视频）见兄弟仓库 `embodied-policy-zoo/docs/ACT_IMPLEMENTATION_GUIDE.md`。

---

## 7. 后续规划

- ~~对接 LeRobot 做模仿学习训练~~：ACT 冒烟训练已跑通（见 6.1）；后续扩量训练 BC / Diffusion Policy，输入 `(image, state)`、输出 4 维动作。
- **闭环评测**：把训练策略接回 `PushCubeEnv`，用成功率 / 平均步数 / 回报评估，与专家基线对比。
- **数据扩展**：增加立方体初始位姿随机性与多目标点，提升策略泛化；按需引入更丰富的相机视角。
- **真实迁移预留**：接口与 LeRobot 对齐，后续可替换为真实机器人遥操作数据。

---

## 目录结构

```
mujoco-studio-lab/
├── assets/
│   ├── franka/                  # 官方 Panda 模型 + panda_mocap.xml（无 actuator）
│   ├── scenes/push_cube.xml     # 任务场景（mocap+weld + 立方体 + 目标 + 双相机）
│   ├── expert_push_demo.mp4/.gif# 10 秒专家演示（本页顶部）
│   ├── scene_overview.png       # 场景全景截图
│   ├── camera_observation.png   # 相机观测视角截图
│   ├── goal_reached.png         # 目标到达特写截图
│   ├── eval_random_rollout.mp4  # LeRobot 随机策略评估视频
│   └── *.png / demo.*           # 其余验证图与 WebViewer 热重载录屏
├── envs/
│   ├── push_cube_env.py         # Gymnasium 环境（观测/动作/奖励/终止/步进）
│   ├── lerobot_push_cube_env.py # LeRobot 兼容封装 + 注册 + 反归一化
│   ├── test_env.py / test_reward.py
├── configs/
│   ├── act_push_cube.yaml       # ACT 冒烟训练配置（100 步 / CPU）
│   └── act_baseline.yaml        # ACT 基线配置（10 epoch / 数据缓存优化）
├── scripts/
│   ├── collect_demos.py         # 专家演示生成 + LeRobot 导出 + 验证（三段式）
│   ├── stress_test.py           # 全链路压测
│   ├── record_expert_video.py   # 离屏录制演示视频 + 关键截图
│   ├── test_lerobot_push_cube.py      # 环境单步验证 + 原生 make_env
│   ├── rollout_lerobot_push_cube.py   # 官方 rollout + 评估视频
│   ├── record_demo.py           # WebViewer 热重载录屏复现
│   └── start_*.sh               # 一键启动脚本
├── utils/
│   ├── vision.py                # 离屏渲染 / PNG 导出 / 黑帧检测 / 帧差
│   └── validation.py            # 接触穿透检查 / 数据对齐 / 重置稳定性
├── data/
│   ├── push_cube_demos/         # LeRobot v3 数据集（入库）
│   └── eval_rollout_metrics.json      # rollout 评估指标
├── docs/                        # env / scene / task / integration 说明
├── push_sim.py / model.xml / simulate.py   # WebViewer 串流 + 热重载 demo
└── README.md
```

## 开发记录

- [docs/env.md](docs/env.md) — 环境搭建、WebViewer 串流与热重载验证
- [docs/scene.md](docs/scene.md) — 场景骨架（Panda + 桌面 + 双相机）
- [docs/task.md](docs/task.md) — 交互物体、mocap 驱动、观测相机校准、Gym 接口、奖励
- [docs/integration.md](docs/integration.md) — 全链路压测、Bug 修复、穿模调查与结论

**版本**：`v0.0.2-lerobot-ready`（里程碑：LeRobot 数据集 / 环境 / ACT 训练全链路就绪）。
里程碑为 `v0.0.1-scene-ready`。

---

## 全量训练 + 标准化评估（v0.0.3）

- **环境**：lerobot 环境 torch 重装为 2.6.0+cu124，解锁 RTX A6000（训练 ~28 step/s，比 CPU 快约 280×）。
- **数据**：`scripts/collect_demos_v2.py` 扩充到 **40 条全成功演示**（立方体 + 机械臂起点双重随机偏移），
  LeRobot v3 数据集 40 ep / 1524 帧，8:2 划分；`scripts/preprocessing.py` 固化归一化规则。
- **训练**：`configs/act_full_train.yaml`，4000 步（≈50 epoch）GPU 全量训练，验证损失 **0.281→0.144** 单调下降，
  每 5 epoch 存 checkpoint。bf16 会让内置 rollout 的 `.numpy()` 报错，已改 fp32。
- **评估**：`scripts/eval_act.py`，3 seeds × 10 = 30 次离屏评估；基线 **成功率 30%、平均完成步数 36.8、
  平均距离误差 0.134m**（成功回合 0.023m）。`scripts/record_dual_view.py` 生成双视角演示
  `assets/eval_dual_view.mp4`（左 global_cam + 右 top_cam）。
- 完整报告见 `docs/TRAINING_EVAL_REPORT.md`。

**版本**：`v0.0.3-full-training-eval`（里程碑：全量 GPU 训练 + 标准化评估体系）。


## 问题分析 + 针对性调优实验（v0.0.4）

- **失败分析**（`scripts/analyze_failures.py`）：基线 30% 的 21 个失败中，95.2% 是「推偏/方向不准」，
  EE 已接近立方体 8.3cm——感知/接近不是瓶颈。轨迹级根因：ACT 输出恒定满速 +x 推、不会侧修正/停止。
- **14 组消融**（`scripts/ablation_pipeline.py`，结果 `data/ablation_results.json`）：
  chunk 8/12/16（10%/16.7%/3.3%）、lr 1e-4/3e-4/5e-4（16.7%/26.7%/23.3%）、
  temporal ensembling / 闭环重规划 nas1/4/10 全部 ≤ 基线 30%；图像增强使距离误差 0.192→0.148
  但完整 4000 步训练后成功率反降至 13.3%。
- **关键探针**：立方体初始偏移缩窄到 ±1cm 成功率仍 26.7% → 瓶颈是模型方向控制能力，非初始分布难度。
- **结论**：30% 是当前数据规模(40条)+模型容量下的真实上限；70% 目标需质变（数据量级提升、
  改进动作表征/闭环控制、更强策略），已列入 `docs/TUNING_REPORT.md` 后续方向。
- 完整报告：`docs/FAILURE_ANALYSIS_REPORT.md`、`docs/TUNING_REPORT.md`；基线归档不变。


## 代码质量与测试

- 格式：Python 源码统一用 `black`（行宽 88）格式化；`isort` 使用 black profile，
  但含 `sys.path` 注入或显式导入顺序依赖的入口脚本会跳过，以免破坏环境注册副作用。
- 测试：在对应 conda 环境、仓库根目录执行 `pytest` 一键运行（配置见 `pytest.ini`）。
  覆盖环境重置/步进/观测维度、数据集读取与批次格式、模型前向与多步想象。
- 开发工具版本见 `requirements-dev.txt`；许可证见 `LICENSE`（MIT）。
