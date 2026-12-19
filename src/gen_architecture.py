"""生成系统架构图（替换文档里的 ASCII 字符画）。

产出 docs/architecture.png

用法：python src/gen_architecture.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

for name in ("Microsoft YaHei", "SimHei"):
    try:
        matplotlib.font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [name]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

C_LAYER = "#EAF0F7"
C_BATCH = "#2E5C8A"
C_SPEED = "#E8833A"
C_SERV = "#5B8C5A"
C_EDGE = "#8FA8C0"

fig, ax = plt.subplots(figsize=(11, 8.2), dpi=150)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=10, tc="#1A1A1A", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
                                linewidth=1.2, facecolor=fc, edgecolor=ec))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", linespacing=1.6)


def arrow(x1, y1, x2, y2, color=C_EDGE, style="-|>", lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=16, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


# 层标签
layers = [
    (88, "数据源层"),
    (74, "接入层"),
    (54, "计算层"),
    (30, "结果存储层"),
    (12, "可视化层"),
]
for y, label in layers:
    ax.text(2, y + 5, label, fontsize=10, color="#55606B", rotation=90,
            va="center", ha="center", fontweight="bold")

# 1 数据源
box(14, 86, 34, 9, "MovieLens 公开数据集\nratings / movies / tags", C_LAYER, C_EDGE)
box(52, 86, 34, 9, "自造行为日志\n播放 / 收藏 / 跳出（JSON 流）", C_LAYER, C_EDGE)

# 2 接入
box(14, 72, 34, 9, "离线：本地文件 / HDFS put", C_LAYER, C_EDGE)
box(52, 72, 34, 9, "实时：监听目录（file source）", C_LAYER, C_EDGE)

# 3 计算层：批 + 流
box(10, 40, 38, 26,
    "批处理层 Batch\n\n清洗 → Parquet 分区\nSpark SQL 多维统计\nMLlib ALS 训练 + 评估",
    "#F4F8FC", C_BATCH, fs=9.5)
box(52, 40, 38, 26,
    "速度层 Speed\n\nStructured Streaming\nWatermark + 滑动窗口\n实时热门榜 / 跳出率告警",
    "#FDF3EB", C_SPEED, fs=9.5)

# 4 存储
box(10, 24, 80, 10,
    "结果存储层    Parquet / CSV 落盘    ·    模型文件 als_model    ·    Checkpoint",
    C_LAYER, C_EDGE, fs=9.5)

# 5 可视化
box(10, 6, 38, 10, "静态图表\nmatplotlib（14 张）", C_LAYER, C_SERV, fs=9)
box(52, 6, 38, 10, "交互查询\ninfer.py 单用户推荐", C_LAYER, C_SERV, fs=9)

# 箭头
arrow(31, 86, 31, 81)
arrow(69, 86, 69, 81)
arrow(31, 72, 31, 66)
arrow(69, 72, 69, 66)
arrow(29, 40, 29, 34)
arrow(71, 40, 71, 34)
arrow(29, 24, 29, 16)
arrow(71, 24, 71, 16)

ax.text(50, 97.5, "系统架构：Lambda 简化版（批处理层 + 速度层 + 服务层）",
        ha="center", fontsize=13, fontweight="bold")

out = C.ROOT / "docs" / "architecture.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, bbox_inches="tight", facecolor="white")
print(f"已生成 {out.relative_to(C.ROOT)}")
