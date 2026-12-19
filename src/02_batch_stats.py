"""步骤 2：离线多维统计（Spark SQL / DataFrame）。

产出 output/stat/*.csv：
  overview              全局概览（评分数、用户数、电影数、稀疏度、均分）
  top_movies_hot        热门榜（按评价人数，纯计数口径）
  top_movies_best       口碑榜（贝叶斯平均，解决小样本偏高问题）
  genre_stats           各类型评分与评价量
  genre_cooccur         类型共现（support / confidence / lift 三指标）
  user_level_summary    用户活跃度分层汇总
  user_profile          每用户活跃度与评分偏置
  trend_by_{year,month,weekday,hour}
  heatmap_weekday_hour  星期 × 小时热力图矩阵
  rating_dist           评分值分布

用法：python src/02_batch_stats.py [--topn 20] [--min-votes 50]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topn", type=int, default=20, help="榜单与共现分析 Top-N")
    ap.add_argument("--min-votes", type=int, default=50,
                    help="贝叶斯平均的 m 值：低于该评价数的电影会被拉向全局均分")
    ap.add_argument("--parquet", default=str(C.DATA_PARQUET))
    return ap.parse_args()


def main():
    args = parse_args()
    topn, m = args.topn, args.min_votes
    pq = Path(args.parquet)
    C.banner(f"步骤 2 / 离线多维统计（Top-{topn}, m={m}）")

    from pyspark.sql import functions as F

    spark = C.get_spark("02-batch-stats")
    ratings = spark.read.parquet(str(pq / "ratings"))
    movies = spark.read.parquet(str(pq / "movies"))
    mg = spark.read.parquet(str(pq / "movies_genres"))
    ratings.createOrReplaceTempView("ratings")
    movies.createOrReplaceTempView("movies")
    mg.createOrReplaceTempView("movies_genres")

    # ---------- 2.1 全局概览 ----------
    n_users = ratings.select("user_id").distinct().count()
    n_movies = ratings.select("movie_id").distinct().count()
    n_ratings = ratings.count()
    stats = ratings.agg(
        F.round(F.avg("rating"), 4).alias("avg_rating"),
        F.min("rating").alias("min_rating"),
        F.max("rating").alias("max_rating"),
    ).first()
    overview = spark.createDataFrame([(
        n_ratings, n_users, n_movies,
        round(1 - n_ratings / (n_users * n_movies), 6),
        stats["avg_rating"], stats["min_rating"], stats["max_rating"],
    )], "n_ratings long, n_users int, n_movies int, sparsity double, "
       "avg_rating double, min_rating double, max_rating double")
    C.save_csv(overview, "overview")
    print(f"  概览：{n_ratings:,} 评分 / {n_users:,} 用户 / {n_movies:,} 电影 / "
          f"稀疏度 {1 - n_ratings / (n_users * n_movies):.4%}")

    # ---------- 2.2 电影维度：热门榜 / 口碑榜 ----------
    movie_agg = (ratings.groupBy("movie_id")
                 .agg(F.count("*").alias("votes"),
                      F.round(F.avg("rating"), 4).alias("avg_rating"),
                      F.round(F.stddev("rating"), 4).alias("std_rating"))
                 .join(movies.select("movie_id", "title", "year"), "movie_id", "left"))

    hot = movie_agg.orderBy(F.desc("votes"), F.desc("avg_rating")).limit(topn)
    C.save_csv(hot, "top_movies_hot")

    # 贝叶斯平均：WR = v/(v+m)·R + m/(v+m)·C
    C_global = float(stats["avg_rating"])
    best = (movie_agg
            .withColumn("bayes_rating",
                        F.round(
                            F.col("votes") / (F.col("votes") + F.lit(m)) * F.col("avg_rating")
                            + F.lit(m) / (F.col("votes") + F.lit(m)) * F.lit(C_global), 4))
            .filter(F.col("votes") >= 20)          # 评价数太少的直接不进榜
            .orderBy(F.desc("bayes_rating"), F.desc("votes"))
            .limit(topn))
    C.save_csv(best, "top_movies_best")

    # ---------- 2.3 类型维度 ----------
    genre_stats = (mg.join(ratings, "movie_id")
                   .groupBy("genre")
                   .agg(F.count("*").alias("n_ratings"),
                        F.countDistinct("movie_id").alias("n_movies"),
                        F.round(F.avg("rating"), 4).alias("avg_rating"),
                        F.round(F.stddev("rating"), 4).alias("std_rating"))
                   .filter(F.col("n_ratings") >= 50)
                   .orderBy(F.desc("n_ratings")))
    C.save_csv(genre_stats, "genre_stats")

    # 类型共现：Apriori 三指标（support / confidence / lift）
    g1 = mg.select(F.col("movie_id"), F.col("genre").alias("g1"))
    g2 = mg.select(F.col("movie_id"), F.col("genre").alias("g2"))
    pair = (g1.join(g2, "movie_id")
              .filter(F.col("g1") < F.col("g2"))
              .groupBy("g1", "g2").agg(F.countDistinct("movie_id").alias("pair_cnt")))
    g_cnt = mg.groupBy("genre").agg(F.countDistinct("movie_id").alias("g_cnt"))
    n_mv = mg.select("movie_id").distinct().count()

    cooc = (pair
            .join(g_cnt.withColumnRenamed("genre", "g1")
                       .withColumnRenamed("g_cnt", "cnt_a"), "g1")
            .join(g_cnt.withColumnRenamed("genre", "g2")
                       .withColumnRenamed("g_cnt", "cnt_b"), "g2")
            .withColumn("support", F.round(F.col("pair_cnt") / F.lit(n_mv), 6))
            .withColumn("confidence_a_to_b", F.round(F.col("pair_cnt") / F.col("cnt_a"), 4))
            .withColumn("confidence_b_to_a", F.round(F.col("pair_cnt") / F.col("cnt_b"), 4))
            .withColumn("lift", F.round((F.col("pair_cnt") / F.lit(n_mv))
                                        / ((F.col("cnt_a") / F.lit(n_mv))
                                           * (F.col("cnt_b") / F.lit(n_mv))), 4))
            .orderBy(F.desc("lift"))
            .limit(topn))
    C.save_csv(cooc, "genre_cooccur")

    # ---------- 2.4 用户维度 ----------
    user_profile = (ratings.groupBy("user_id")
                    .agg(F.count("*").alias("n_ratings"),
                         F.round(F.avg("rating"), 4).alias("avg_rating"),
                         F.round(F.stddev("rating"), 4).alias("std_rating"),
                         F.min("ts").alias("first_ts"),
                         F.max("ts").alias("last_ts"))
                    .withColumn("bias", F.round(F.col("avg_rating") - F.lit(C_global), 4)))
    user_profile = user_profile.withColumn(
        "level",
        F.when(F.col("n_ratings") < 20, "长尾(<20)")
         .when(F.col("n_ratings") <= 100, "一般(20~100)")
         .otherwise("高活(>100)"))
    C.save_csv(user_profile.orderBy(F.desc("n_ratings")), "user_profile")

    user_level = (user_profile.groupBy("level")
                  .agg(F.count("*").alias("n_users"),
                       F.sum("n_ratings").alias("n_ratings"),
                       F.round(F.avg("n_ratings"), 2).alias("avg_ratings_per_user"),
                       F.round(F.avg("avg_rating"), 4).alias("avg_rating"),
                       F.round(F.avg("bias"), 4).alias("avg_bias"))
                  .orderBy(F.desc("n_users")))
    C.save_csv(user_level, "user_level_summary")

    # ---------- 2.5 时间维度 ----------
    for col in ("year", "month", "weekday", "hour"):
        t = (ratings.groupBy(col)
             .agg(F.count("*").alias("n_ratings"),
                  F.round(F.avg("rating"), 4).alias("avg_rating"),
                  F.countDistinct("user_id").alias("n_users"))
             .orderBy(col))
        C.save_csv(t, f"trend_by_{col}")

    heat = (ratings.groupBy("weekday", "hour")
            .agg(F.count("*").alias("n_ratings"))
            .orderBy("weekday", "hour"))
    C.save_csv(heat, "heatmap_weekday_hour")

    # ---------- 2.6 评分分布 ----------
    dist = (ratings.groupBy("rating")
            .agg(F.count("*").alias("n"))
            .withColumn("pct", F.round(F.col("n") / F.lit(n_ratings), 6))
            .orderBy("rating"))
    C.save_csv(dist, "rating_dist")

    # ---------- 核心 SQL 单独存档，供报告展示 ----------
    sql_dir = C.ROOT / "sql"
    sql_dir.mkdir(exist_ok=True)
    (sql_dir / "top_movies.sql").write_text(
        f"""-- 口碑榜：贝叶斯平均（m = {m}，C = {C_global:.4f}）
SELECT m.movie_id,
       m.title,
       COUNT(*)                          AS votes,
       ROUND(AVG(r.rating), 4)           AS avg_rating,
       ROUND(COUNT(*) / (COUNT(*) + {m}) * AVG(r.rating)
             + {m} / (COUNT(*) + {m}) * {C_global:.4f}, 4) AS bayes_rating
FROM ratings r
JOIN movies m USING (movie_id)
GROUP BY m.movie_id, m.title
HAVING COUNT(*) >= 20
ORDER BY bayes_rating DESC, votes DESC
LIMIT {topn};
""", encoding="utf-8")

    (sql_dir / "genre_stats.sql").write_text(
        """-- 各类型评分与评价量（genres 已爆炸为一行一类型）
SELECT g.genre,
       COUNT(*)                        AS n_ratings,
       COUNT(DISTINCT r.movie_id)      AS n_movies,
       ROUND(AVG(r.rating), 4)         AS avg_rating
FROM movies_genres g
JOIN ratings r USING (movie_id)
GROUP BY g.genre
HAVING COUNT(*) >= 50
ORDER BY n_ratings DESC;
""", encoding="utf-8")

    (sql_dir / "user_profile.sql").write_text(
        """-- 用户画像：活跃度 + 评分偏置（相对全局均分）
WITH u AS (
  SELECT user_id,
         COUNT(*)                AS n_ratings,
         AVG(rating)             AS avg_rating
  FROM ratings GROUP BY user_id
), c AS (SELECT AVG(rating) AS g FROM ratings)
SELECT u.user_id, u.n_ratings, ROUND(u.avg_rating, 4) AS avg_rating,
       ROUND(u.avg_rating - c.g, 4)                   AS bias,
       CASE WHEN u.n_ratings < 20  THEN '长尾'
            WHEN u.n_ratings <= 100 THEN '一般'
            ELSE '高活' END                            AS level
FROM u CROSS JOIN c
ORDER BY u.n_ratings DESC;
""", encoding="utf-8")

    (sql_dir / "heatmap_weekday_hour.sql").write_text(
        """-- 星期 × 小时 活跃热力图
SELECT dayofweek(ts) AS weekday, hour(ts) AS hour, COUNT(*) AS n_ratings
FROM ratings
GROUP BY dayofweek(ts), hour(ts)
ORDER BY weekday, hour;
""", encoding="utf-8")

    spark.stop()
    print("\n完成。下一步：python src/03_recommend_als.py")


if __name__ == "__main__":
    main()
