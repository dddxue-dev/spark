"""单用户推荐查询：输出指定用户的 Top-N 电影。

默认优先用因子矩阵 factors.npz 现场点积计算（不启动 Spark，秒出）；
因子文件缺失时自动回退到加载 ALS 模型（Spark）。也可用 --engine 强制指定。

用法：
  python src/infer.py --user 1
  python src/infer.py --user 1 --explain --n 10
  python src/infer.py --user 999999          # 演示冷启动兜底
  python src/infer.py --user 100 --engine spark   # 强制走 Spark 模型
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", type=int, required=True, help="用户 ID")
    ap.add_argument("--n", type=int, default=10, help="推荐条数")
    ap.add_argument("--explain", action="store_true", help="输出推荐理由")
    ap.add_argument("--parquet", default=str(C.DATA_PARQUET))
    ap.add_argument("--model", default=str(C.OUT_MODEL / "als_model"))
    ap.add_argument("--engine", default="auto", choices=["auto", "numpy", "spark"],
                    help="auto=有 factors.npz 就用 numpy，否则 Spark")
    return ap.parse_args()


def _print_cold_start(uid: int, n: int) -> None:
    print(f"  [冷启动] 用户 {uid} 无历史评分，退回口碑榜兜底"
          f"（贝叶斯平均，非个性化）\n")
    import pandas as pd
    best = pd.read_csv(C.OUT_STAT / "top_movies_best.csv").head(n)
    out = best[["title", "year", "votes", "bayes_rating"]].copy()
    out.columns = ["电影", "年份", "评价数", "贝叶斯均分"]
    out.index = range(1, len(out) + 1)
    print(out.to_string())


def _numpy_infer(args, factors_path: Path) -> None:
    """纯 numpy 即时推荐：用户向量 · 物品向量 → 屏蔽已评分 → Top-N。"""
    import numpy as np
    import pandas as pd

    pq = Path(args.parquet)
    z = np.load(factors_path)
    U = z["user_factors"]
    uids = z["user_ids"]
    if "all_item_ids" in z.files:      # 全量物品：与 ALS 模型原生推荐一致
        i_ids, I = z["all_item_ids"], z["all_item_factors"]
    else:                              # 兜底：仅候选池
        i_ids, I = z["item_ids"], z["item_factors"]

    ratings = pd.read_parquet(pq / "ratings", columns=["user_id", "movie_id", "rating"])
    mine = ratings[ratings["user_id"] == args.user]
    uid = args.user

    print("\n" + "=" * 70)
    print(f"  用户 {uid} 的 Top-{args.n} 推荐")
    print("=" * 70)

    if mine.empty:
        _print_cold_start(uid, args.n)
        return

    hit = np.where(uids == uid)[0]
    if len(hit) == 0:            # 有评分但不在模型里（训练集未覆盖）
        _print_cold_start(uid, args.n)
        return

    n_seen = len(mine)
    avg = round(float(mine["rating"].mean()), 2)
    print(f"  历史评分数：{n_seen}    平均分：{avg}\n")

    # 推荐理由：用户评分 >= 4 的影片里出现最多的类型
    top_genres: list[str] = []
    if args.explain:
        mg = pd.read_parquet(pq / "movies_genres", columns=["movie_id", "genre"])
        liked = mine[mine["rating"] >= 4.0].merge(mg, on="movie_id")
        top_genres = liked["genre"].value_counts().head(3).index.tolist()
        print(f"  你偏好的类型（评分>=4 的电影）：{'、'.join(top_genres)}\n")

    # 点积打分 → 屏蔽已评分 → 取 Top-N
    scores = U[hit[0]] @ I.T
    rated = set(mine["movie_id"].tolist())
    scores[np.isin(i_ids, list(rated))] = -1e18
    k = min(args.n, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]

    movies = pd.read_parquet(pq / "movies", columns=["movie_id", "title", "year"])
    mmap = movies.set_index("movie_id")[["title", "year"]].to_dict("index")
    gmap: dict[int, str] = {}
    if args.explain:
        mg = pd.read_parquet(pq / "movies_genres", columns=["movie_id", "genre"])
        gmap = mg.groupby("movie_id")["genre"].apply("/".join).to_dict()

    rows = []
    for j in top:
        mid = int(i_ids[j])
        meta = mmap.get(mid, {})
        rows.append({
            "movie_id": mid,
            "title": meta.get("title", f"(movieId={mid})"),
            "year": meta.get("year"),
            "genres": gmap.get(mid, ""),
            "pred_score": round(float(scores[j]), 3),
        })

    disp = pd.DataFrame({
        "电影": [str(r["title"])[:40] for r in rows],
        "年份": ["" if r["year"] is None or r["year"] != r["year"] else str(int(r["year"]))
                 for r in rows],
        "预测分": [f"{r['pred_score']:.3f}" for r in rows],
    })
    if args.explain:
        def reason(g: str) -> str:
            if not g:
                return ""
            hitg = [x for x in str(g).split("/") if x in top_genres]
            return f"因为你喜欢 {'、'.join(hitg)}" if hitg else "高分相似影片"
        disp["推荐理由"] = [reason(r["genres"]) for r in rows]
    disp.index = range(1, len(disp) + 1)
    print(disp.to_string())

    print("\n注：预测分来自 ALS 隐向量内积，仅用于排序，不等价于真实评分。")


def _spark_infer(args) -> None:
    """Spark 路径：加载 ALS 模型计算（原有逻辑）。"""
    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"找不到模型 {model_path}，先跑 python src/03_recommend_als.py")

    from pyspark.ml.recommendation import ALSModel
    from pyspark.sql import functions as F

    spark = C.get_spark("infer", shuffle=4)
    pq = Path(args.parquet)
    movies = spark.read.parquet(str(pq / "movies")).select("movie_id", "title", "year")
    mg = spark.read.parquet(str(pq / "movies_genres"))
    ratings = spark.read.parquet(str(pq / "ratings")).select("user_id", "movie_id", "rating")

    model = ALSModel.load(str(model_path))
    uid = args.user

    seen = ratings.filter(F.col("user_id") == uid).select("movie_id")
    n_seen = seen.count()

    print("\n" + "=" * 70)
    print(f"  用户 {uid} 的 Top-{args.n} 推荐")
    print("=" * 70)

    # ---------- 冷启动：模型里没有这个用户 ----------
    if n_seen == 0:
        _print_cold_start(uid, args.n)
        spark.stop()
        return

    print(f"  历史评分数：{n_seen}    平均分："
          f"{ratings.filter(F.col('user_id') == uid).agg(F.round(F.avg('rating'), 2)).first()[0]}\n")

    recs = (model.recommendForUserSubset(spark.createDataFrame([(uid,)], "user_id int"), args.n * 3)
            .select("user_id", F.explode("recommendations").alias("r"))
            .select(F.col("r.movie_id").alias("movie_id"), F.col("r.rating").alias("pred_score"))
            # 过滤掉用户已经打过分的电影（recommendForUserSubset 的固有行为）
            .join(seen, "movie_id", "left_anti")
            .orderBy(F.desc("pred_score"))
            .limit(args.n)
            .join(movies, "movie_id", "left"))

    # ---------- 推荐理由：用户偏爱类型 ∩ 推荐电影类型 ----------
    if args.explain:
        liked = (ratings.filter((F.col("user_id") == uid) & (F.col("rating") >= 4.0))
                 .join(mg, "movie_id")
                 .groupBy("genre").agg(F.count("*").alias("c"))
                 .orderBy(F.desc("c")).limit(3).toPandas())
        top_genres = liked["genre"].tolist()
        print(f"  你偏好的类型（评分>=4 的电影）：{'、'.join(top_genres)}\n")
        gmap = (mg.groupBy("movie_id")
                .agg(F.concat_ws("/", F.collect_list("genre")).alias("genres")))
        recs = recs.join(gmap, "movie_id", "left")
    else:
        top_genres = []
        recs = recs.withColumn("genres", F.lit(""))

    rows = recs.select("movie_id", "title", "year", "genres",
                       F.round("pred_score", 3).alias("pred_score")).toPandas()

    import pandas as pd

    disp = pd.DataFrame({
        "电影": rows["title"].astype(str).str.slice(0, 40),
        "年份": rows["year"].apply(lambda v: "" if v != v else str(int(v))),
        "预测分": rows["pred_score"].map(lambda v: f"{v:.3f}"),
    })
    if args.explain:
        def reason(g):
            if not g:
                return ""
            hit = [x for x in str(g).split("/") if x in top_genres]
            return f"因为你喜欢 {'、'.join(hit)}" if hit else "高分相似影片"
        disp["推荐理由"] = rows["genres"].apply(reason)
    disp.index = range(1, len(disp) + 1)
    print(disp.to_string())

    print("\n注：预测分来自 ALS 隐向量内积，仅用于排序，不等价于真实评分。")
    spark.stop()


def main():
    args = parse_args()
    factors = Path(args.model).parent / "factors.npz"
    if args.engine == "spark":
        _spark_infer(args)
    elif args.engine == "numpy" or factors.exists():
        if not factors.exists():
            raise SystemExit(f"找不到因子矩阵 {factors}，先跑 python src/03_recommend_als.py")
        _numpy_infer(args, factors)
    else:
        _spark_infer(args)


if __name__ == "__main__":
    main()
