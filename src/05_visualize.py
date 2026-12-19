"""步骤 5：生成报告图表（pandas + matplotlib，13 张）。

产出 output/figures/*.png

用法：python src/05_visualize.py [--stat output/stat] [--out output/figures]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------- 中文字体 ----------
for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC"):
    try:
        matplotlib.font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [name]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

C_MAIN, C_ALT, C_WARN = "#2E5C8A", "#E8833A", "#C0392B"


def read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"  [skip] 缺文件 {path.name}")
        return None
    return pd.read_csv(path)


def save(fig, name: str, out: Path):
    p = out / f"{name}.png"
    fig.savefig(p)
    plt.close(fig)
    print(f"  [fig] {p.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stat", default=str(C.OUT_STAT))
    ap.add_argument("--model", default=str(C.OUT_MODEL))
    ap.add_argument("--out", default=str(C.OUT_FIG))
    args = ap.parse_args()

    stat, model, out = Path(args.stat), Path(args.model), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    C.banner("步骤 5 / 生成图表")

    # ---------- 1 评分分布 ----------
    d = read(stat / "rating_dist.csv")
    if d is not None:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.bar(d["rating"], d["n"], width=0.35, color=C_MAIN)
        ax.set_xlabel("评分值")
        ax.set_ylabel("评价条数")
        ax.set_title("评分值分布")
        for x, y in zip(d["rating"], d["n"]):
            ax.text(x, y, f"{y / d['n'].sum():.1%}", ha="center", va="bottom", fontsize=7)
        save(fig, "fig01_rating_dist", out)

    # ---------- 2 热门榜 ----------
    d = read(stat / "top_movies_hot.csv")
    if d is not None:
        t = d.head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 4.6))
        ax.barh(t["title"].str.slice(0, 32), t["votes"], color=C_MAIN)
        ax.set_xlabel("评价人数")
        ax.set_title("热门榜 Top-10（按评价人数）")
        save(fig, "fig02_top_movies_hot", out)

    # ---------- 3 口碑榜 ----------
    d = read(stat / "top_movies_best.csv")
    if d is not None:
        t = d.head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 4.6))
        ax.barh(t["title"].str.slice(0, 32), t["bayes_rating"], color=C_ALT)
        ax.set_xlim(t["bayes_rating"].min() - 0.15, t["bayes_rating"].max() + 0.08)
        ax.set_xlabel("贝叶斯平均分")
        ax.set_title("口碑榜 Top-10（贝叶斯平均，抑制小样本偏高）")
        save(fig, "fig03_top_movies_best", out)

    # ---------- 4 类型统计 ----------
    d = read(stat / "genre_stats.csv")
    if d is not None:
        t = d.sort_values("n_ratings", ascending=False).head(12)
        fig, ax1 = plt.subplots(figsize=(10, 4.6))
        ax1.bar(t["genre"], t["n_ratings"], color=C_MAIN, alpha=0.85)
        ax1.set_ylabel("评价条数", color=C_MAIN)
        ax1.tick_params(axis="x", rotation=35)
        ax2 = ax1.twinx()
        ax2.plot(t["genre"], t["avg_rating"], "o-", color=C_WARN, lw=1.8)
        ax2.set_ylabel("平均评分", color=C_WARN)
        ax2.set_ylim(t["avg_rating"].min() - 0.15, t["avg_rating"].max() + 0.1)
        ax1.set_title("各类型评价量与平均评分")
        save(fig, "fig04_genre_stats", out)

        # ---------- 5 类型雷达图 ----------
        r = t.head(8)
        labels = r["genre"].tolist()
        vals = r["avg_rating"].tolist()
        ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        vals_c = vals + vals[:1]
        ang_c = ang + ang[:1]
        fig = plt.figure(figsize=(6.2, 6.2))
        ax = fig.add_subplot(111, polar=True)
        ax.plot(ang_c, vals_c, color=C_MAIN, lw=2)
        ax.fill(ang_c, vals_c, color=C_MAIN, alpha=0.22)
        ax.set_xticks(ang)
        ax.set_xticklabels(labels, fontsize=9)
        lo = min(vals) - 0.2
        ax.set_ylim(lo, max(vals) + 0.15)
        ax.set_title("类型平均评分雷达图（Top-8 评价量）", pad=22)
        save(fig, "fig05_genre_radar", out)

    # ---------- 6 类型共现（lift 热力图） ----------
    d = read(stat / "genre_cooccur.csv")
    if d is not None:
        pivot = d.pivot_table(index="g1", columns="g2", values="lift", aggfunc="max")
        pivot = pivot.fillna(0)
        keep = sorted(set(d["g1"]) | set(d["g2"]))
        pivot = pivot.reindex(index=keep, columns=keep).fillna(0)
        fig, ax = plt.subplots(figsize=(7.4, 6.2))
        im = ax.imshow(pivot.values, cmap="YlOrRd")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        ax.set_title("类型共现 Lift（>1 表示正相关）")
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.grid(False)
        save(fig, "fig06_genre_cooccur", out)

    # ---------- 7 用户长尾 + 偏置 ----------
    d = read(stat / "user_profile.csv")
    if d is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        s = d["n_ratings"].sort_values(ascending=False).values
        axes[0].loglog(np.arange(1, len(s) + 1), s, ".", ms=3, color=C_MAIN)
        axes[0].set_xlabel("用户排名（log）")
        axes[0].set_ylabel("评价条数（log）")
        axes[0].set_title("用户活跃度长尾分布")
        axes[1].hist(d["bias"], bins=40, color=C_ALT, edgecolor="white")
        axes[1].axvline(0, color="k", ls="--", lw=1)
        axes[1].set_xlabel("评分偏置（个人均分 − 全局均分）")
        axes[1].set_ylabel("用户数")
        axes[1].set_title("用户评分偏置分布")
        save(fig, "fig07_user_longtail", out)

    # ---------- 8 年度趋势 ----------
    d = read(stat / "trend_by_year.csv")
    if d is not None:
        t = d[d["n_ratings"] >= 10]
        fig, ax1 = plt.subplots(figsize=(9, 4.2))
        ax1.bar(t["year"], t["n_ratings"], color=C_MAIN, alpha=0.8)
        ax1.set_xlabel("年份")
        ax1.set_ylabel("评价条数", color=C_MAIN)
        ax2 = ax1.twinx()
        ax2.plot(t["year"], t["avg_rating"], "o-", color=C_WARN, lw=1.8, ms=4)
        ax2.set_ylabel("平均评分", color=C_WARN)
        ax1.set_title("评价量与平均评分的年度趋势")
        save(fig, "fig08_trend_year", out)

    # ---------- 9 星期×小时热力图 ----------
    d = read(stat / "heatmap_weekday_hour.csv")
    if d is not None:
        pivot = d.pivot_table(index="weekday", columns="hour", values="n_ratings",
                              aggfunc="sum").fillna(0)
        fig, ax = plt.subplots(figsize=(11, 3.4))
        im = ax.imshow(pivot.values, aspect="auto", cmap="Blues")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(["周日", "周一", "周二", "周三", "周四", "周五", "周六"]
                           [:len(pivot.index)])
        ax.set_xticks(range(0, 24, 2))
        ax.set_xticklabels(range(0, 24, 2))
        ax.set_xlabel("小时")
        ax.set_title("星期 × 小时 活跃热力图")
        fig.colorbar(im, ax=ax, shrink=0.9)
        ax.grid(False)
        save(fig, "fig09_heatmap_weekday_hour", out)

    # ---------- 10 模型对比 ----------
    d = read(model / "model_compare.csv")
    if d is not None:
        fig, ax = plt.subplots(figsize=(9, 4.2))
        x = np.arange(len(d))
        ax.bar(x - 0.2, d["rmse"], width=0.4, label="RMSE", color=C_MAIN)
        ax.bar(x + 0.2, d["mae"], width=0.4, label="MAE", color=C_ALT)
        ax.set_xticks(x)
        ax.set_xticklabels(d["model"], rotation=12, fontsize=8)
        ax.set_ylim(d[["rmse", "mae"]].min().min() - 0.1,
                    d[["rmse", "mae"]].max().max() + 0.08)
        ax.set_ylabel("误差（越小越好）")
        ax.set_title("基线模型 vs ALS 的 RMSE / MAE 对比")
        ax.legend()
        save(fig, "fig10_model_compare", out)

    # ---------- 11/12 参数曲线 + 收敛曲线 ----------
    d = read(model / "grid_search.csv")
    if d is not None:
        a = d[(d["reg"] == 0.1) & (d["iter"] == 15)].sort_values("rank")
        if len(a) >= 2:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(a["rank"], a["rmse"], "o-", color=C_MAIN, lw=2)
            for _, r in a.iterrows():
                ax.annotate(f"{r['rmse']:.4f}", (r["rank"], r["rmse"]),
                            textcoords="offset points", xytext=(0, 8), fontsize=8)
            ax.set_xlabel("rank（隐向量维度）")
            ax.set_ylabel("RMSE")
            ax.set_title("RMSE 随 rank 变化（reg=0.1, iter=15）")
            save(fig, "fig11_grid_rank", out)

        b = d[(d["rank"] == 20) & (d["reg"] == 0.1)].sort_values("iter")
        if len(b) >= 2:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(b["iter"], b["rmse"], "s-", color=C_ALT, lw=2)
            for _, r in b.iterrows():
                ax.annotate(f"{r['rmse']:.4f}", (r["iter"], r["rmse"]),
                            textcoords="offset points", xytext=(0, 8), fontsize=8)
            ax.set_xlabel("maxIter（迭代次数）")
            ax.set_ylabel("RMSE")
            ax.set_title("收敛曲线：RMSE 随迭代次数变化（rank=20, reg=0.1）")
            save(fig, "fig12_grid_iter", out)

        c = d[(d["rank"] == 20) & (d["iter"] == 15)].sort_values("reg")
        if len(c) >= 2:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(c["reg"], c["rmse"], "^-", color=C_WARN, lw=2)
            ax.set_xscale("log")
            ax.set_xlabel("regParam（正则化系数，对数轴）")
            ax.set_ylabel("RMSE")
            ax.set_title("RMSE 随正则化系数变化（rank=20, iter=15）")
            save(fig, "fig13_grid_reg", out)

    # ---------- 14 推荐结果类型构成 ----------
    d = read(model / "demo_rec_genre.csv")
    if d is not None and len(d):
        piv = d.pivot_table(index="genre", columns="user_id", values="n", aggfunc="sum").fillna(0)
        piv = piv.loc[piv.sum(axis=1).sort_values(ascending=False).index].head(10)
        fig, ax = plt.subplots(figsize=(9, 4.4))
        piv.plot(kind="bar", ax=ax, color=[C_MAIN, C_ALT, C_WARN, "#5B8C5A"][:piv.shape[1]])
        ax.set_xlabel("类型")
        ax.set_ylabel("推荐条数")
        ax.set_title("示例用户 Top-10 推荐结果的类型构成")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="user_id")
        save(fig, "fig14_recommend_genre", out)

    n = len(list(out.glob("*.png")))
    print(f"\n共生成 {n} 张图 → {out.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
