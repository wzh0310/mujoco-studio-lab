# configs —— 配置体系与一键入口

## 两层配置

| 文件 | 用途 |
|---|---|
| `configs/default.yaml` | 一键入口 `train.py` / `eval.py` / `demo.py` 的默认配置：路径占位符 + 底层脚本参数 |
| `configs/act_*.yaml` / `configs/ablation_*.yaml` | LeRobot 训练专用超参数（由底层训练脚本读取），历史实验全部保留 |

两层不互相覆盖：`default.yaml` 的 `train.args.config_path` 指向其中一份 LeRobot 配置。

## 一键入口

在 `mujoco` 环境、仓库根目录执行：

```bash
python train.py --dry-run                          # 先看拼出的命令
python train.py                                    # 按默认配置训练
python train.py --set train.args.config_path=configs/act_full_train.yaml
python eval.py --set eval.args.checkpoint=<checkpoint 绝对路径>
python demo.py                                     # 录制 WebViewer 交互片段（需先启动 viewer）
```

- `--config` 可指向任意 YAML；`--set` 支持点分路径覆盖，路径写错会直接报错，不会静默忽略。
- `paths` 段的 `${VAR}` 优先读同名环境变量，未设置时按仓库相对位置推导，克隆到任意机器都无需改绝对路径。

## 关键参数含义与可调范围

| 参数 | 含义 | 可调范围 / 约束 |
|---|---|---|
| `paths.STUDIO_LAB_ROOT` | 本仓库绝对路径 | 默认由脚本位置推导，可用环境变量覆盖 |
| `paths.OUTPUTS_DIR` | 训练 checkpoint 与实验输出根目录 | 建议指向有足够磁盘的目录 |
| `paths.MUJOCO_MODEL_PATH` | MuJoCo 场景 XML | 改场景时需同步更新 |
| `paths.WEBVIEWER_URL` | WebViewer 地址 | 默认 `http://127.0.0.1:8081/` |
| `eval.args.seeds` | 评估固定种子 | 建议保持 3 个，与历史结果可比 |
| `eval.args.episodes-per-seed` | 每种子回合数 | >=10 才有统计意义 |
| `eval.args.max-steps` | 单回合最大步数 | 1~50，环境上限 50 |
| `eval.args.record-success` | 录制成功回合数 | 0~N，0 表示不录制 |

LeRobot 训练配置内部参数（chunk_size、optimizer_lr、image_transforms 等）见各 YAML 内注释与
`embodied-policy-zoo/docs/ACT动作分块消融报告.md`。
