"""步骤 1：数据预处理 —— 原始 CSV → 清洗 → Parquet 分区存储。

产出：
  data/parquet/ratings/        按 year 分区（userId, movieId, rating, ts, year）
  data/parquet/movies/         含 year、genres 列表
  data/parquet/movies_genres/  genres 爆炸为多行（一电影一类型一行）
  data/parquet/tags/
  output/stat/data_quality.csv 数据质量报告

用法：python src/01_preprocess.py [--raw data/raw] [--out data/parquet]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(C.DATA_RAW))
    ap.add_argument("--out", default=str(C.DATA_PARQUET))
    return ap.parse_args()


def main():
    args = parse_args()
    raw = Path(args.raw) / C.ML_DIR
    out = Path(args.out)
    C.banner("步骤 1 / 数据预处理")

    from pyspark.sql import functions as F
    from pyspark.sql.types import (DoubleType, IntegerType, LongType,
                                   StringType, StructField, StructType)
    from pyspark.sql.window import Window

    spark = C.get_spark("01-preprocess")

    # ---------- 显式 Schema，避免 inferSchema 猜错类型 ----------
    ratings_schema = StructType([
        StructField("userId", IntegerType(), True),
        StructField("movieId", IntegerType(), True),
        StructField("rating", DoubleType(), True),
        StructField("timestamp", LongType(), True),
    ])
    movies_schema = StructType([
        StructField("movieId", IntegerType(), True),
        StructField("title", StringType(), True),
        StructField("genres", StringType(), True),
    ])
    tags_schema = StructType([
        StructField("userId", IntegerType(), True),
        StructField("movieId", IntegerType(), True),
        StructField("tag", StringType(), True),
        StructField("timestamp", LongType(), True),
    ])

    r_raw = spark.read.csv(str(raw / "ratings.csv"), header=True, schema=ratings_schema)
    m_raw = spark.read.csv(str(raw / "movies.csv"), header=True, schema=movies_schema)
    t_raw = spark.read.csv(str(raw / "tags.csv"), header=True, schema=tags_schema)

    n_raw = r_raw.count()
    print(f"原始评分行数：{n_raw:,}")

    # ---------- 数据质量探查（清洗前） ----------
    q = r_raw.agg(
        F.count("*").alias("rows"),
        F.sum(F.col("userId").isNull().cast("int")).alias("null_user"),
        F.sum(F.col("movieId").isNull().cast("int")).alias("null_movie"),
        F.sum(F.col("rating").isNull().cast("int")).alias("null_rating"),
        F.sum((~F.col("rating").between(0.5, 5.0)).cast("int")).alias("rating_out_of_range"),
        F.sum((F.col("timestamp") <= 0).cast("int")).alias("ts_invalid"),
        F.countDistinct("userId").alias("distinct_users"),
        F.countDistinct("movieId").alias("distinct_movies"),
    ).toPandas()

    # 完全重复行 + 同一 (user, movie) 多次评分
    dup_exact = n_raw - r_raw.dropDuplicates().count()
    dup_pair = n_raw - r_raw.select("userId", "movieId").dropDuplicates().count()
    q["duplicate_rows"] = dup_exact
    q["duplicate_user_movie_pairs"] = dup_pair
    print(q.T)

    # ---------- 清洗 ----------
    r = (r_raw
         .dropna(subset=["userId", "movieId", "rating", "timestamp"])
         .filter(F.col("rating").between(0.5, 5.0))
         .filter((F.col("userId") > 0) & (F.col("movieId") > 0))
         .filter(F.col("timestamp") > 0))

    # 同一用户对同一电影多次评分：保留最新一条（窗口去重）
    w = Window.partitionBy("userId", "movieId").orderBy(F.col("timestamp").desc())
    r = (r.withColumn("_rn", F.row_number().over(w))
          .filter(F.col("_rn") == 1)
          .drop("_rn"))

    r = (r.withColumnRenamed("userId", "user_id")
          .withColumnRenamed("movieId", "movie_id")
          .withColumn("ts", F.to_timestamp(F.from_unixtime("timestamp")))
          .withColumn("year", F.year("ts"))
          .withColumn("month", F.month("ts"))
          .withColumn("weekday", F.dayofweek("ts"))   # 1=周日
          .withColumn("hour", F.hour("ts")))

    # ---------- movies：抽年份、genres 拆数组 ----------
    m = (m_raw.dropna(subset=["movieId", "title"])
         .withColumnRenamed("movieId", "movie_id")
         .withColumn("year",
                     F.regexp_extract("title", r"\((\d{4})\)\s*$", 1).cast("int"))
         .withColumn("genres_arr",
                     F.when(F.col("genres") == "(no genres listed)", F.array())
                      .otherwise(F.split("genres", r"\|"))))

    mg = (m.select("movie_id", "title", "year", F.explode("genres_arr").alias("genre"))
           .filter(F.col("genre").isNotNull() & (F.col("genre") != "")))

    t = (t_raw.dropna(subset=["userId", "movieId", "tag"])
          .withColumnRenamed("userId", "user_id")
          .withColumnRenamed("movieId", "movie_id")
          .withColumn("ts", F.to_timestamp(F.from_unixtime("timestamp"))))

    # ---------- 写 Parquet ----------
    C.save_parquet(r, out / "ratings", partition_by=["year"])
    C.save_parquet(m, out / "movies")
    C.save_parquet(mg, out / "movies_genres")
    C.save_parquet(t, out / "tags")

    n_clean = r.count()
    print(f"清洗后评分行数：{n_clean:,}  （去掉 {n_raw - n_clean:,} 行）")
    print(f"电影数：{m.count():,}   类型展开行数：{mg.count():,}")

    # ---------- 数据质量报告 ----------
    report = q.assign(
        rows_after_clean=n_clean,
        rows_removed=n_raw - n_clean,
        movies=m.count(),
        movie_genre_rows=mg.count(),
        tags=t.count(),
        sparsity=round(1 - n_clean / (q["distinct_users"].iloc[0] * q["distinct_movies"].iloc[0]), 6),
    )
    C.save_csv(spark.createDataFrame(report), "data_quality")

    spark.stop()
    print("\n完成。下一步：python src/02_batch_stats.py")


if __name__ == "__main__":
    main()
