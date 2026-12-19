"""生成甘特图与里程碑时间轴（7 天冲刺版）。

产出：
  docs/gantt_7d.png       工作包 × 日期 甘特图
  docs/milestone_7d.png   里程碑时间轴

用法：python src/gen_gantt.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from datetime import date

for name in ("Microsoft YaHei", "SimHei"):
    try:
        matplotlib.font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [name]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

D0 = date(2026, 12, 9)

# (工作包, 负责人, 起始日偏移, 持续天数, 颜色)
TASKS = [
    ("WP1 数据工程",        "B", 0, 2, "#2E5C8A"),
    ("WP2 离线统计",        "C", 1, 2, "#3C7A9E"),
    ("WP3 推荐算法",        "D", 1, 3, "#E8833A"),
    ("WP3b 网格搜索",       "D", 3, 2, "#F0A860"),
    ("WP4 实时流",          "E", 2, 3, "#5B8C5A"),
    ("WP5 静态图表",        "C", 1, 4, "#8FA8C0"),
    ("WP6 文档与统稿",      "A", 0, 9, "#B5651D"),
    ("报告撰写",            "全员", 5, 4, "#C9A227"),
    ("预演与回归",          "A", 8, 2, "#7A7A7A"),
    ("正式演示",            "A", 11, 1, "#C0392B"),
]

MILESTONES = [
    (date(2026, 12, 9),  "M1 环境与数据就绪"),
    (date(2026, 12, 11), "M2 离线链路可演示"),
    (date(2026, 12, 13), "M3 全流程一键跑通"),
    (date(2026, 12, 18), "M4 报告定稿+预演通过"),
    (date(2026, 12, 20), "M5 正式演示"),
]


def gantt():
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=150)
    for i, (name, who, off, dur, color) in enumerate(TASKS):
        y = len(TASKS) - i
        start = mdates.date2num(D0) + off
        ax.barh(y, dur, left=start, height=0.55, color=color, alpha=0.9,
                edgecolor="white", linewidth=1)
        ax.text(start + dur + 0.15, y, who, va="center", fontsize=8.5, color="#333")
    ax.set_yticks([len(TASKS) - i for i in range(len(TASKS))])
    ax.set_yticklabels([t[0] for t in TASKS], fontsize=9.5)
    ax.set_ylim(0.3, len(TASKS) + 0.8)

    ax.set_xlim(mdates.date2num(D0) - 0.5, mdates.date2num(date(2026, 12, 21)))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8.5)

    for d, label in MILESTONES:
        ax.axvline(mdates.date2num(d), color="#C0392B", ls="--", lw=1.1, alpha=0.75)
    ax.axvspan(mdates.date2num(date(2026, 12, 14)),
               mdates.date2num(date(2026, 12, 20)), color="#C0392B", alpha=0.06)
    ax.text(mdates.date2num(date(2026, 12, 17)), 0.55, "第 16 周 · 随堂演示窗口",
            ha="center", fontsize=8.5, color="#C0392B")

    ax.set_xlabel("日期（2026 年）")
    ax.set_title("7 天冲刺甘特图（右侧字母为责任人）", fontsize=12, pad=12)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out = C.ROOT / "docs" / "gantt_7d.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"已生成 {out.relative_to(C.ROOT)}")


def milestone():
    fig, ax = plt.subplots(figsize=(11.5, 2.6), dpi=150)
    ax.axhline(0, color="#8FA8C0", lw=2.2, zorder=1)
    n = len(MILESTONES)
    xs = [mdates.date2num(d) for d, _ in MILESTONES]
    for i, ((d, label), x) in enumerate(zip(MILESTONES, xs)):
        up = i % 2 == 0
        ax.plot(x, 0, "o", ms=11, color="#2E5C8A", zorder=3,
                markeredgecolor="white", markeredgewidth=1.6)
        ax.annotate(f"{d:%m/%d}\n{label}", (x, 0),
                    xytext=(0, 34 if up else -40), textcoords="offset points",
                    ha="center", fontsize=8.8,
                    color="#1A1A1A",
                    arrowprops=dict(arrowstyle="-", color="#B8C4D0", lw=1))
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(-1.6, 1.6)
    ax.axis("off")
    ax.set_title("里程碑时间轴（12/09 起，12/20 演示）", fontsize=11.5, pad=6)
    fig.tight_layout()
    out = C.ROOT / "docs" / "milestone_7d.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"已生成 {out.relative_to(C.ROOT)}")


if __name__ == "__main__":
    gantt()
    milestone()
