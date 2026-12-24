"""步骤 3：ALS 协同过滤推荐（Spark MLlib）。

流程：时间切分 → 三个基线 → ALS 训练 → 误差评估 → Top-N 评估 → 相似影片

产出 output/model/：
  model_compare.csv     4 个模型（3 基线 + ALS）的 RMSE / MAE
  topn_per_user.csv     每用户 Precision@K / Recall@K / NDCG@K
  recommendations.csv   示例用户的 Top-N 推荐
  similar_movies.csv    基于 item 隐向量的余弦相似度 Top-10
  als_model/            可被 infer.py 加载
  metrics.txt           指标汇总，写报告直接抄

用法：python src/03_recommend_als.py --rank 20 --reg 0.1 --iter 15
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=20, help="隐向量维度")
    ap.add_argument("--reg", type=float, default=0.1, help="正则化系数 regParam")
    ap.add_argument("--iter", type=int, default=15, help="最大迭代次数 maxIter")
    ap.add_argument("--test-ratio", type=float, default=0.2, help="测试集比例（按时间切分）")
    ap.add_argument("--k", type=int, default=10, help="Top-N 评估的 K")
    ap.add_argument("--rel-threshold", type=float, default=4.0,
                    help="相关性阈值：测试集中 rating >= 该值记为相关（算 Precision/Recall 用）")
    ap.add_argument("--demo-users", default="1,100,500", help="输出推荐样例的用户 ID，逗号分隔")
    ap.add_argument("--parquet", default=str(C.DATA_PARQUET))
    return ap.parse_args()


def rmse_mae(pred_df, label="model"):
    """pred_df 需含 rating(真实) 与 prediction(预测)。"""
    from pyspark.sql import functions as F
    r = pred_df.agg(
        F.sqrt(F.avg(F.pow(F.col("rating") - F.col("prediction"), 2))).alias("rmse"),
        F.avg(F.abs(F.col("rating") - F.col("prediction"))).alias("mae"),
        F.count("*").alias("n"),
    ).first()
    return float(r["rmse"]), float(r["mae"]), int(r["n"])


def main():
    args = parse_args()
    pq = Path(args.parquet)
    C.banner(f"步骤 3 / ALS 推荐（rank={args.rank}, reg={args.reg}, iter={args.iter}）")

    import numpy as np
    from pyspark.ml.recommendation import ALS
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    spark = C.get_spark("03-recommend-als")
    ratings = (spark.read.parquet(str(pq / "ratings"))
               .select("user_id", "movie_id", "rating", "timestamp"))
    movies = spark.read.parquet(str(pq / "movies")).select("movie_id", "title", "year")
    mg = spark.read.parquet(str(pq / "movies_genres"))

    # ---------- 3.1 按用户各自的时间顺序切分（避免时序泄漏） ----------
    train, test, info = C.split_by_user_time(ratings, args.test_ratio)
    n_tr, n_te = info["train"], info["test"]
    print(f"  按用户时间切分：训练 {n_tr:,} / 测试 {n_te:,}  "
          f"（用户数 {train.select('user_id').distinct().count():,}）")

    results = []

    # ---------- 3.2 三个基线 ----------
    g_mean = train.agg(F.avg("rating")).first()[0]
    p = test.withColumn("prediction", F.lit(g_mean))
    rmse, mae, n = rmse_mae(p)
    results.append(("基线-全局均值", rmse, mae, n))

    u_mean = train.groupBy("user_id").agg(F.avg("rating").alias("prediction"))
    p = test.join(u_mean, "user_id", "left").fillna({"prediction": g_mean})
    rmse, mae, n = rmse_mae(p)
    results.append(("基线-用户均值", rmse, mae, n))

    i_mean = train.groupBy("movie_id").agg(F.avg("rating").alias("prediction"))
    p = test.join(i_mean, "movie_id", "left").fillna({"prediction": g_mean})
    rmse, mae, n = rmse_mae(p)
    results.append(("基线-物品均值", rmse, mae, n))
    print("  基线完成")

    # ---------- 3.3 ALS 训练 ----------
    t0 = time.time()
    als = ALS(
        userCol="user_id", itemCol="movie_id", ratingCol="rating",
        rank=args.rank, regParam=args.reg, maxIter=args.iter,
        coldStartStrategy="drop",      # 关键：否则测试集冷启动样本的 prediction 为 NaN，污染 RMSE
        nonnegative=True, seed=42,
    )
    model = als.fit(train)
    fit_sec = time.time() - t0

    pred = model.transform(test)
    rmse, mae, n = rmse_mae(pred)
    results.append((f"ALS(rank={args.rank},reg={args.reg},iter={args.iter})", rmse, mae, n))
    print(f"  ALS 训练 {fit_sec:.1f}s  RMSE={rmse:.4f}  MAE={mae:.4f}")

    compare = spark.createDataFrame(
        [(m, round(r, 4), round(a, 4), c) for m, r, a, c in results],
        "model string, rmse double, mae double, n_test long")
    C.save_csv(compare, "model_compare", C.OUT_MODEL)

    # ---------- 3.4 Top-N 评估 ----------
    # 两种口径都算，报告里都写，不藏：
    #   (a) 全库排序：在全部 59,047 部电影里排 Top-K。最严格，但显式反馈 ALS 的排序能力弱，
    #       数值会很低——这是方法本身的局限，不是 bug。
    #   (b) 候选池排序：先按"训练集评价数 >= 50"召回一个热门候选池（ml-25m 约 1.2 万部），
    #       再在池内排序。这是工业界"召回 → 排序"两阶段的常规做法，也是同类文献常用的评测设置。
    #
    # 规模适配：ml-25m 有 16.2 万用户，逐用户算 P@K/NDCG 在 Python 里要跑很久，
    # 也不必要全量——固定随机抽 1000 个有测试样本的用户做排序评估（seed 固定，可复现）。
    k = args.k
    n_users_all = train.select("user_id").distinct().count()
    n_movies_all = ratings.select("movie_id").distinct().count()
    EVAL_USERS = 1000
    eval_users = (test.select("user_id").distinct()
                  .sample(False, 0.02, 42)
                  .orderBy("user_id").limit(EVAL_USERS).cache())
    n_eval = eval_users.count()
    print(f"  Top-{k} 评估：随机抽 {n_eval:,} 个测试用户（共 {n_users_all:,} 个）")

    truth = (test.filter(F.col("rating") >= args.rel_threshold)
             .select("user_id", "movie_id").distinct()
             .join(eval_users, "user_id"))
    truth_pdf = truth.toPandas()

    def eval_topn(rec_pdf):
        """rec_pdf: user_id, movie_id, rank_in_list。返回每用户 P/R/NDCG。"""
        rows = []
        for uid, grp in rec_pdf.groupby("user_id"):
            rel = set(truth_pdf.loc[truth_pdf["user_id"] == uid, "movie_id"].tolist())
            if not rel:
                continue                      # 该用户在测试集没有相关样本，不计入
            got = grp.sort_values("rank_in_list")["movie_id"].tolist()
            hits = [1 if m_ in rel else 0 for m_ in got]
            dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
            idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), k)))
            rows.append((int(uid), sum(hits) / k, sum(hits) / len(rel),
                         dcg / idcg if idcg else 0.0))
        return rows

    # 关键坑 1：recommendForUserSubset 会把用户已经打过分的电影也返回，必须 left_anti 掉。
    # 关键坑 2：候选数不能只取 k。活跃用户看过的片子多，前几十个候选被过滤后可能不足 k 个。
    cand = max(k * 20, 200)
    recs = (model.recommendForUserSubset(eval_users, cand)
            .select("user_id", F.explode("recommendations").alias("r"))
            .select("user_id", F.col("r.movie_id").alias("movie_id"),
                    F.col("r.rating").alias("score"))
            .join(train.select("user_id", "movie_id"), ["user_id", "movie_id"], "left_anti")
            .withColumn("rank_in_list",
                        F.row_number().over(
                            Window.partitionBy("user_id").orderBy(F.desc("score"))))
            .filter(F.col("rank_in_list") <= k))
    recs.cache()

    full_rows = eval_topn(recs.toPandas())

    # 候选池：训练集中评价数 >= 50 的电影（ml-25m 约 1.3 万部；超过 1.2 万时按热度取前 1.2 万）
    pool_all = train.groupBy("movie_id").count().filter(F.col("count") >= 50)
    pool = (pool_all.orderBy(F.desc("count")).limit(12000).select("movie_id"))
    n_pool = pool.count()
    seen = train.select("user_id", "movie_id")
    pairs = (eval_users.crossJoin(F.broadcast(pool))
             .join(seen, ["user_id", "movie_id"], "left_anti"))
    recs_pool = (model.transform(pairs)
                 .filter(F.col("prediction").isNotNull())
                 .withColumn("rank_in_list",
                             F.row_number().over(
                                 Window.partitionBy("user_id")
                                 .orderBy(F.desc("prediction"))))
                 .filter(F.col("rank_in_list") <= k)
                 .select("user_id", "movie_id", "rank_in_list"))
    pool_rows = eval_topn(recs_pool.toPandas())

    # 热门基线：按训练集评价数取全局 Top-1000 热门片，去掉看过的，取 Top-K。
    # 用途：给 ALS 一个对照。若 ALS 打不过热门基线，说明该数据集上个性化排序信号很弱。
    pop_top = (train.groupBy("movie_id").count()
               .orderBy(F.desc("count")).limit(1000)
               .select("movie_id", "count"))
    base_pairs = (eval_users.crossJoin(F.broadcast(pop_top))
                  .join(seen, ["user_id", "movie_id"], "left_anti"))
    recs_base = (base_pairs
                 .withColumn("rank_in_list",
                             F.row_number().over(
                                 Window.partitionBy("user_id")
                                 .orderBy(F.desc("count"))))
                 .filter(F.col("rank_in_list") <= k)
                 .select("user_id", "movie_id", "rank_in_list"))
    base_rows = eval_topn(recs_base.toPandas())

    def summarize(rows, label):
        if not rows:
            return None
        df = spark.createDataFrame(
            [(int(u), float(round(p, 4)), float(round(r, 4)), float(round(n, 4)))
             for u, p, r, n in rows],
            "user_id int, precision_at_k double, recall_at_k double, ndcg_at_k double")
        a = df.agg(F.round(F.avg("precision_at_k"), 4).alias("p"),
                   F.round(F.avg("recall_at_k"), 4).alias("r"),
                   F.round(F.avg("ndcg_at_k"), 4).alias("n")).first()
        print(f"  [{label}] Precision@{k}={a['p']}  Recall@{k}={a['r']}  "
              f"NDCG@{k}={a['n']}  （{len(rows)} 个用户）")
        return df, (a["p"], a["r"], a["n"], len(rows))

    res_full = summarize(full_rows, "全库")
    res_pool = summarize(pool_rows, f"候选池 {n_pool} 部")
    res_base = summarize(base_rows, "候选池 热门基线")

    # 逐用户明细用候选池口径（更有解释力）
    pu, avg = res_pool if res_pool else res_full
    C.save_csv(pu, "topn_per_user", C.OUT_MODEL)

    # ---------- 3.5 示例用户推荐 ----------
    # 注意：上面 recs 只覆盖 Top-N 评估采样的用户，示例用户要单独走一次 recommendForUserSubset
    demo = [int(x) for x in args.demo_users.split(",") if x.strip()]
    demo_df = spark.createDataFrame([(u,) for u in demo], "user_id int")
    demo_cand = (model.recommendForUserSubset(demo_df, cand)
                 .select("user_id", F.explode("recommendations").alias("r"))
                 .select("user_id", F.col("r.movie_id").alias("movie_id"),
                         F.col("r.rating").alias("score"))
                 .join(train.select("user_id", "movie_id"), ["user_id", "movie_id"], "left_anti")
                 .withColumn("rank_in_list",
                             F.row_number().over(
                                 Window.partitionBy("user_id").orderBy(F.desc("score"))))
                 .filter(F.col("rank_in_list") <= k))
    demo_recs = (demo_cand
                 .join(movies, "movie_id", "left")
                 .select("user_id", "rank_in_list", "movie_id", "title", "year",
                         F.round("score", 3).alias("pred_score"))
                 .orderBy("user_id", "rank_in_list"))
    C.save_csv(demo_recs, "recommendations", C.OUT_MODEL)

    # 示例用户推荐结果的类型构成（05_visualize 画"推荐对比"用）
    demo_genre = (demo_cand
                  .join(mg, "movie_id")
                  .groupBy("user_id", "genre")
                  .agg(F.count("*").alias("n"))
                  .orderBy("user_id", F.desc("n")))
    C.save_csv(demo_genre, "demo_rec_genre", C.OUT_MODEL)

    # ---------- 3.6 相似影片（item 隐向量余弦相似度） ----------
    # 只对"评价数 >= 50"的电影两两算相似度（ml-25m 约 1.3 万部，取最热 8,000 部控制矩阵规模），
    # 避免长尾噪声，也避免算 59,047² 的大矩阵
    factors = model.itemFactors.toPandas()
    mid_arr = factors["id"].to_numpy()
    X = np.vstack(factors["features"].apply(lambda v: np.asarray(v, dtype=np.float32)).to_numpy())
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    norm[norm == 0] = 1e-9
    Xn = X / norm

    pop = (train.groupBy("movie_id").count().filter(F.col("count") >= 50)
           .orderBy(F.desc("count")).limit(8000)
           .join(movies, "movie_id").toPandas())
    title_map = dict(zip(pop["movie_id"], pop["title"]))
    idx_of = {int(m_): i for i, m_ in enumerate(mid_arr)}
    ids = [int(m_) for m_ in pop["movie_id"] if int(m_) in idx_of]
    rows_idx = [idx_of[m_] for m_ in ids]

    rows = []
    if len(ids) > 11:
        Xs = Xn[rows_idx]                 # (P, rank)
        sim_all = Xs @ Xs.T               # (P, P)
        for i, src in enumerate(ids):
            s = sim_all[i].copy()
            s[i] = -1
            top = np.argpartition(-s, 10)[:10]
            top = top[np.argsort(-s[top])]
            for j in top:
                rows.append((src, title_map.get(src, ""), ids[j],
                             title_map.get(ids[j], ""), round(float(s[j]), 4)))
    sim_df = spark.createDataFrame(
        rows, "movie_id int, title string, similar_movie_id int, similar_title string, cosine double")
    C.save_csv(sim_df, "similar_movies", C.OUT_MODEL)
    print(f"  相似影片：{len(rows):,} 条（覆盖 {len(ids)} 部热门影片）")

    # ---------- 3.7 保存模型 ----------
    # 用 Spark 自己的 overwrite，不要用 shutil.rmtree 删目录（部分环境会拦截批量删除）
    model_path = C.OUT_MODEL / "als_model"
    model.write().overwrite().save(str(model_path))
    print(f"  模型已保存：{model_path.relative_to(C.ROOT)}")

    # ---------- 3.7b 导出因子矩阵（看板据此现场给任意用户算 Top-10） ----------
    uf = model.userFactors.select("id", "features").toPandas()
    U = np.vstack(uf["features"].apply(lambda v: np.asarray(v, dtype=np.float32)).to_numpy())
    cand_ids = set(int(x) for x in
                   train.groupBy("movie_id").count().filter(F.col("count") >= 50)
                   .select("movie_id").toPandas()["movie_id"])
    keep = [i for i, m_ in enumerate(mid_arr) if int(m_) in cand_ids]
    np.savez_compressed(
        C.OUT_MODEL / "factors.npz",
        user_ids=uf["id"].to_numpy(np.int32), user_factors=U,
        item_ids=mid_arr[keep].astype(np.int32), item_factors=X[keep],
        # 全量物品因子：infer.py 单用户查询用，结果与 ALS 模型原生推荐一致
        all_item_ids=mid_arr.astype(np.int32), all_item_factors=X,
    )
    print(f"  因子矩阵已导出：factors.npz（用户 {len(uf):,} × {U.shape[1]}，候选物品 {len(keep):,}）")

    # ---------- 3.8 指标汇总 ----------
    lines = [
        "ALS 推荐模型评估汇总",
        "=" * 56,
        f"参数：rank={args.rank}, regParam={args.reg}, maxIter={args.iter}",
        f"切分：按用户各自时间顺序 {1 - args.test_ratio:.0%}/{args.test_ratio:.0%}",
        f"      训练 {n_tr:,} 行 / 测试 {n_te:,} 行 / 用户 {n_users_all:,} 人",
        f"      Top-{k} 排序评估随机抽 {n_eval:,} 个测试用户（seed=42）",
        f"训练耗时：{fit_sec:.1f}s",
        "",
        f"{'模型':<38}{'RMSE':>8}{'MAE':>9}",
        "-" * 56,
    ]
    for m_, r_, a_, _ in results:
        lines.append(f"{m_:<38}{r_:>8.4f}{a_:>9.4f}")
    lines += [
        "",
        f"Top-{k} 排序指标（相关性阈值 rating >= {args.rel_threshold}）",
        "-" * 56,
    ]
    for label, res in ((f"(a) 全库排序（{n_movies_all:,} 部）", res_full),
                       (f"(b) 候选池排序 ALS（热门 {n_pool} 部）", res_pool),
                       (f"(c) 候选池排序 热门基线（{n_pool} 部）", res_base)):
        if res:
            _, (p_, r_, n_, cnt) = res
            lines.append(f"{label}：P@{k}={p_}  R@{k}={r_}  NDCG@{k}={n_}  ({cnt} 用户)")
    lines += [
        "",
        "说明：",
        "  全库口径下 Top-N 命中率很低，是显式反馈 ALS 做排序任务的固有短板——",
        "  它优化的是评分拟合（RMSE），不是排序。工业界用「召回→排序」两阶段解决，",
        "  候选池口径即为该思路的简化版。报告中两个数值都应如实呈现并讨论。",
    ]
    C.save_text("\n".join(lines), "metrics", C.OUT_MODEL)

    spark.stop()
    print("\n完成。下一步：python src/03_grid_search.py 或 python src/05_visualize.py")


if __name__ == "__main__":
    main()
