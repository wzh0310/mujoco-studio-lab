"""Generate the README results chart from real evaluation data.

Reads data/ablation_results.json and docs/TRAINING_EVAL_REPORT.md values that
were measured in the container. No fabricated numbers.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

ablation = json.loads((ROOT / "data/ablation_results.json").read_text(encoding="utf-8"))
base = json.loads((ROOT / "data/eval_act_metrics.json").read_text(encoding="utf-8"))

# Panel 1: 14-group ablation success rate (real), baseline reference from report.
items = sorted(ablation.items(), key=lambda kv: kv[1].get("success_rate", 0), reverse=True)
labels = [k for k, _ in items]
rates = [v.get("success_rate", 0) * 100 for _, v in items]
ns = [v.get("n_rollouts", 0) for _, v in items]

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.55, 1]})

ax = axes[0]
colors = ["#2e7d32" if r >= 30 else "#1565c0" for r in rates]
bars = ax.barh(range(len(labels)), rates, color=colors)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=9)
ax.invert_yaxis()
ax.axvline(30, color="#c62828", linestyle="--", linewidth=1.6, label="基线成功率 30%（40 条数据）")
ax.set_xlabel("闭环成功率 (%)", fontsize=10)
ax.set_title("14 组消融的闭环成功率（每组真实 rollout）", fontsize=12, fontweight="bold")
ax.set_xlim(0, 40)
ax.grid(axis="x", alpha=0.3)
for b, r, n in zip(bars, rates, ns):
    ax.text(r + 0.5, b.get_y() + b.get_height() / 2, f"{r:.1f}% (n={n})", va="center", fontsize=8)
ax.legend(loc="lower right", fontsize=9)

ax = axes[1]
ax.axis("off")
ax.set_title("基线核心指标（40 条数据 / 4000 步）", fontsize=12, fontweight="bold", pad=18)
rows = [
    ("任务成功率", f"{base['success_rate']*100:.1f}%  (9/30)"),
    ("平均完成步数", f"{base['avg_completion_steps']:.1f}"),
    ("平均距离误差", f"{base['avg_distance_error']:.3f} m"),
    ("成功回合误差", f"{base['avg_distance_error_success']:.3f} m"),
    ("平均总奖励", f"{base['avg_total_reward']:+.2f}"),
]
y = 0.88
for name, val in rows:
    ax.text(0.03, y, name, transform=ax.transAxes, fontsize=11, color="#37474f")
    ax.text(0.98, y, val, transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0d47a1", ha="right")
    y -= 0.13
ax.text(0.03, y - 0.02, "验证损失：0.281 → 0.144（step200→4000）", transform=ax.transAxes,
        fontsize=10, color="#2e7d32")
ax.text(0.03, y - 0.13, "评估：3 seeds × 10 episodes = 30 次离屏 rollout", transform=ax.transAxes,
        fontsize=9, color="#546e7a")
ax.text(0.03, y - 0.22, "失败归因：95.2% 为推偏 / 方向不准（21 例）", transform=ax.transAxes,
        fontsize=9, color="#546e7a")

fig.suptitle("PushCube 仿真基座：标准化评估与消融结果（容器内真实数据）", fontsize=14, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = ROOT / "assets/results_overview.png"
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
print("saved", out, out.stat().st_size, "bytes")
