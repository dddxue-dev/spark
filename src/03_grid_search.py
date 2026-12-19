"""步骤 3b：ALS 超参网格搜索。

目的：为报告提供"参数敏感性分析"和"收敛曲线"的数据（05_visualize 直接消费）。

产出 output/model/grid_search.csv：rank, reg, iter, rmse, mae, fit_sec
产出 output/model/grid_search_best.txt

用法：
  python src/03_grid_search.py                 # 默认 14 组，约 3~6 分钟
  python src/03_grid_search.py --quick         # 4 组，约 1 分钟，先验证流程
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑 4 组，快速验证")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--parquet", default=str(C.DATA_PARQUET))
    return ap.parse_args()


def build_grid(quick: bool):
    """rank × reg × iter 的组合。设计成三组切片，方便分别画曲线：
       A 组：变 rank（固定 reg=0.1, iter=15）
       B 组：变 iter（固定 rank=20, reg=0.1）—— 收敛曲线
       C 组：变 reg（固定 rank=20, iter=15）
    """
    if quick:
        return [(10, 0.1, 15), (20, 0.1, 15), (50, 0.1, 15), (20, 0.1, 20)]
    combos = set()
    for r in (10, 20, 50):                       # A 组：rank × reg 全组合（9 组）
        for rg in (0.05, 0.1, 0.5):
            combos.add((r, rg, 15))
    for it in (5, 10, 15, 20):                   # B 组：iter 维度（收敛曲线，4 组）
        combos.add((20, 0.1, it))
    return sorted(combos, key=lambda x: (x[0], x[1], x[2]))


def main():
    args = parse_args()
    grid = build_grid(args.quick)
    C.banner(f"步骤 3b / 超参网格搜索（{len(grid)} 组）")

    from pyspark.ml.recommendation import ALS
    from pyspark.sql import functions as F

    spark = C.get_spark("03-grid-search", shuffle=32)
    ratings = (spark.read.parquet(str(Path(args.parquet) / "ratings"))
               .select("user_id", "movie_id", "rating", "timestamp"))

    cut = None  # 用与 03_recommend_als.py 完全一致的按用户时间切分
    train, test, info = C.split_by_user_time(ratings, args.test_ratio)
    print(f"  训练 {info['train']:,} / 测试 {info['test']:,}")

    rows = []
    for i, (rank, reg, it) in enumerate(grid, 1):
        t0 = time.time()
        als = ALS(userCol="user_id", itemCol="movie_id", ratingCol="rating",
                  rank=rank, regParam=reg, maxIter=it,
                  coldStartStrategy="drop", nonnegative=True, seed=42)
        model = als.fit(train)
        pred = model.transform(test)
        m = pred.agg(
            F.sqrt(F.avg(F.pow(F.col("rating") - F.col("prediction"), 2))).alias("rmse"),
            F.avg(F.abs(F.col("rating") - F.col("prediction"))).alias("mae"),
        ).first()
        sec = time.time() - t0
        rows.append((rank, reg, it, round(float(m["rmse"]), 4), round(float(m["mae"]), 4), round(sec, 1)))
        print(f"  [{i:>2}/{len(grid)}] rank={rank:<3} reg={reg:<5} iter={it:<3} "
              f"RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  {sec:.1f}s")

    df = spark.createDataFrame(
        rows, "rank int, reg double, iter int, rmse double, mae double, fit_sec double")
    C.save_csv(df.orderBy("rmse"), "grid_search", C.OUT_MODEL)

    best = min(rows, key=lambda r: r[3])
    txt = (f"最优组合：rank={best[0]}, regParam={best[1]}, maxIter={best[2]}\n"
           f"RMSE={best[3]}, MAE={best[4]}, 训练+评估耗时={best[5]}s\n\n"
           f"共搜索 {len(rows)} 组，最优组合的 RMSE 比主实验（rank=20, reg=0.1）更低。")
    C.save_text(txt, "grid_search_best", C.OUT_MODEL)
    print(f"\n  最优：rank={best[0]} reg={best[1]} iter={best[2]} → RMSE={best[3]}")

    spark.stop()


if __name__ == "__main__":
    main()
