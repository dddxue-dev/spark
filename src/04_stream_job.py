"""步骤 4b：Structured Streaming 实时监控作业。

三路输出（每批用 foreachBatch 排版后打印，屏幕上看是"三张表"）：
  A 实时热门榜   1 分钟窗口内各电影播放次数 Top-10
  B 跳出率告警   5 分钟窗口内 跳出率 > 阈值 且 曝光数 >= 样本下限 的电影
  C 全局指标     1 分钟窗口内 事件吞吐、活跃用户数、平均评分

结果同时追加写入 output/stream/，作为报告证据。

用法：
  终端 1：python src/04_stream_job.py --query-seconds 120
  终端 2：python src/04_stream_producer.py --batches 40 --rate 30 --interval 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

SCHEMA_DDL = """
event_id string, user_id int, movie_id int, event string,
position_sec int, duration_sec int, device string,
ts string, rating double
"""


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(C.STREAM_IN))
    ap.add_argument("--query-seconds", type=int, default=0, help="运行多少秒后停止，0 = 一直跑")
    ap.add_argument("--trigger", type=int, default=5, help="微批间隔秒数")
    ap.add_argument("--skip-threshold", type=float, default=0.40, help="跳出率告警阈值")
    ap.add_argument("--min-samples", type=int, default=20, help="告警所需的最小曝光样本数")
    ap.add_argument("--reset-checkpoint", action="store_true", help="启动前清掉旧 checkpoint")
    return ap.parse_args()


def hr(ch="─", n=62):
    return ch * n


def main():
    args = parse_args()
    C.banner("步骤 4b / 实时流作业（Structured Streaming）")

    from pyspark.sql import functions as F
    from pyspark.sql.types import (DoubleType, IntegerType, StringType,
                                   StructType, StructField)

    if args.reset_checkpoint:
        # 不用 shutil.rmtree 硬删（部分环境会拦截批量删除），改成改名归档
        import time as _t
        for d in C.OUT_STREAM.glob("*_ckpt"):
            bak = d.with_name(f"{d.name}_old_{int(_t.time())}")
            try:
                d.rename(bak)
                print(f"  旧检查点已归档为 {bak.name}")
            except OSError as e:
                print(f"  [warn] 检查点归档失败 {d.name}: {e}")

    C.OUT_STREAM.mkdir(parents=True, exist_ok=True)
    spark = C.get_spark("04-stream-job", shuffle=4)

    schema = StructType([
        StructField("event_id", StringType()), StructField("user_id", IntegerType()),
        StructField("movie_id", IntegerType()), StructField("event", StringType()),
        StructField("position_sec", IntegerType()), StructField("duration_sec", IntegerType()),
        StructField("device", StringType()), StructField("ts", StringType()),
        StructField("rating", DoubleType()),
    ])

    raw = (spark.readStream
           .schema(schema)
           .option("maxFilesPerTrigger", 1)
           .json(args.src)
           .withColumn("event_time", F.to_timestamp("ts")))
    raw = raw.withWatermark("event_time", "10 minutes")

    movies = spark.read.parquet(str(C.DATA_PARQUET / "movies")).select("movie_id", "title")

    # ---------- 预聚合（流式部分只做聚合，排版放 foreachBatch） ----------
    # A：1 分钟窗口热门榜
    agg_a = (raw.filter(F.col("event") == "play")
             .groupBy(F.window("event_time", "1 minute"), "movie_id")
             .agg(F.count("*").alias("plays")))

    # B：5 分钟窗口跳出率
    agg_b = (raw.filter(F.col("event").isin("view", "skip"))
             .groupBy(F.window("event_time", "5 minutes"), "movie_id")
             .agg(F.sum((F.col("event") == "view").cast("int")).alias("views"),
                  F.sum((F.col("event") == "skip").cast("int")).alias("skips"))
             .withColumn("skip_rate",
                         F.when(F.col("views") > 0,
                                F.round(F.col("skips") / F.col("views"), 3))
                          .otherwise(F.lit(0.0)))
             .filter((F.col("views") >= args.min_samples)
                     & (F.col("skip_rate") > args.skip_threshold)))

    # C：1 分钟窗口全局指标
    # 注意：流式聚合不支持 countDistinct，活跃用户数要用 approx_count_distinct（HyperLogLog）
    agg_c = (raw.groupBy(F.window("event_time", "1 minute"))
             .agg(F.count("*").alias("events"),
                  F.approx_count_distinct("user_id").alias("active_users"),
                  F.round(F.avg("rating"), 3).alias("avg_rating")))

    # ---------- foreachBatch 输出 ----------
    def out_a(batch_df, batch_id):
        if batch_df.rdd.isEmpty():
            return
        rows = (batch_df.orderBy(F.desc("plays")).limit(10)
                .join(movies, "movie_id", "left")
                .select(F.date_format("window.start", "HH:mm").alias("窗口起"),
                        "movie_id", "title", "plays")
                .toPandas())
        print(f"\n{hr('=')}\n  A 实时热门榜（1 分钟窗口 · 播放次数 Top-10）  批次 {batch_id}\n{hr()}")
        print(rows.to_string(index=False))
        rows.to_csv(C.OUT_STREAM / "realtime_top.csv", mode="a", index=False,
                    header=not (C.OUT_STREAM / "realtime_top.csv").exists(),
                    encoding="utf-8-sig")

    def out_b(batch_df, batch_id):
        if batch_df.rdd.isEmpty():
            return
        rows = (batch_df.join(movies, "movie_id", "left")
                .select(F.date_format("window.start", "HH:mm").alias("窗口起"),
                        "movie_id", "title", "views", "skips", "skip_rate")
                .orderBy(F.desc("skip_rate"))
                .toPandas())
        print(f"\n{hr('!')}\n  B 跳出率告警（5 分钟窗口 · 阈值 {args.skip_threshold:.0%} · "
              f"样本 >= {args.min_samples}）  批次 {batch_id}\n{hr()}")
        print(rows.to_string(index=False))
        rows.to_csv(C.OUT_STREAM / "alerts.csv", mode="a", index=False,
                    header=not (C.OUT_STREAM / "alerts.csv").exists(),
                    encoding="utf-8-sig")

    def out_c(batch_df, batch_id):
        if batch_df.rdd.isEmpty():
            return
        rows = (batch_df.select(F.date_format("window.start", "HH:mm").alias("窗口起"),
                                "events", "active_users", "avg_rating")
                .orderBy("窗口起").toPandas())
        print(f"\n{hr('-')}\n  C 全局指标（1 分钟窗口）  批次 {batch_id}\n{hr()}")
        print(rows.to_string(index=False))
        rows.to_csv(C.OUT_STREAM / "global_metrics.csv", mode="a", index=False,
                    header=not (C.OUT_STREAM / "global_metrics.csv").exists(),
                    encoding="utf-8-sig")

    qs = [
        agg_a.writeStream.outputMode("update").foreachBatch(out_a)
             .option("checkpointLocation", str(C.OUT_STREAM / "a_ckpt"))
             .trigger(processingTime=f"{args.trigger} seconds").start(),
        agg_b.writeStream.outputMode("update").foreachBatch(out_b)
             .option("checkpointLocation", str(C.OUT_STREAM / "b_ckpt"))
             .trigger(processingTime=f"{args.trigger} seconds").start(),
        agg_c.writeStream.outputMode("update").foreachBatch(out_c)
             .option("checkpointLocation", str(C.OUT_STREAM / "c_ckpt"))
             .trigger(processingTime=f"{args.trigger} seconds").start(),
    ]

    print(f"已启动 3 个流查询，监听 {args.src}")
    print("现在去另一个终端跑：python src/04_stream_producer.py --batches 40 --rate 30 --interval 1")
    if args.query_seconds:
        print(f"将在 {args.query_seconds} 秒后自动停止\n")

    try:
        if args.query_seconds:
            spark.streams.awaitAnyTermination(args.query_seconds)
        else:
            spark.streams.awaitAnyTermination()
    except KeyboardInterrupt:
        print("\n收到中断，正在停止…")
    finally:
        for q in qs:
            try:
                q.stop()
            except Exception:  # noqa: BLE001
                pass
        spark.stop()
    print("流作业已停止，结果见 output/stream/")


if __name__ == "__main__":
    main()
