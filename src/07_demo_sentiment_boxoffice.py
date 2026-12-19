"""07_demo_sentiment_boxoffice.py — 影评情感分析 + 票房预测（模拟数据演示）

【为什么是模拟数据】
MovieLens ml-25m 只有「用户-电影-评分-时间戳」和标签，没有评论文本、没有票房字段。
猫眼/豆瓣那种「影评 + 票房」板块需要爬虫数据源，本项目没有采集。为了演示这两类
分析方法（文本情感分析 / 回归预测）的完整流程，本脚本用「结构化模拟」生成一份
演示数据集，所有模拟结果都落盘到 output/demo/ 并标注 simulated=true。

【模拟不是瞎编：三条硬约束】
  1) 底座是真的：每部片的评价人数、平均分、上映年份、类型全部来自 ml-25m 真实聚合；
  2) 影评文本由「模板 + 情感词库」拼装，正/中/负面比例由该片真实评分均值驱动
     （评分高的片正面评论更多）→ 情感得分与真实评分应显著正相关，脚本会算 Pearson
     相关系数，作为「模拟数据自洽性」的校验；
  3) 票房由真实热度（评价人数）、真实口碑（平均分）、年份、类型经一个显式公式生成
     并叠加对数正态噪声，再交给 Spark MLlib 去拟合 —— 因此 R² 反映的是「模型能不能
     把生成关系学回来」，不等于真实票房预测能力，这一点必须在报告里写明。

【产出 output/demo/】
  sentiment_reviews.csv    逐条影评（含模板真值标签 + 词典法预测标签 + 情感分）
  sentiment_summary.csv    总体：条数、正/中/负占比、准确率、宏平均 F1、与评分的相关系数
  sentiment_by_genre.csv   各类型：评论数、正面率、平均情感分、真实平均分
  sentiment_by_year.csv    各上映年份：评论数、正面率、平均情感分
  sentiment_movie.csv      每部片：真实均分、评论数、平均情感分、正面率
  sentiment_words.csv      情感词频（正/负/中性词，给词云用）
  boxoffice.csv            每部片：真实特征 + 模拟票房 + 训练/测试标记 + 两个模型预测
  boxoffice_metrics.csv    三个模型（均值基线 / 线性回归 / GBT）RMSE、MAE、R²
  boxoffice_coef.csv       标准化后的线性模型系数（特征重要性）
  boxoffice_top.csv        模拟票房 Top 20
  DEMO_NOTE.txt            数据来源与生成公式说明（答辩被问时照着念）

用法：
  python src/07_demo_sentiment_boxoffice.py
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATA_PARQUET, OUT, ROOT, banner, get_spark  # noqa: E402

OUT_DEMO = OUT / "demo"
SEED = 42

# --------------------------------------------------------------------------- #
# 一、情感词典（词典法：正向词 + 负向词 + 否定词翻转）
# --------------------------------------------------------------------------- #
POS_WORDS = [
    "好看", "佳作", "击中", "紧凑", "在线", "舒服", "出彩", "推荐", "超出预期", "真诚",
    "看哭", "完成度很高", "干净利落", "立住", "惊喜", "上乘", "反转合理", "漂亮", "值得",
    "治愈", "氛围感", "扎实", "精彩", "震撼", "喜欢", "满意", "感动", "出色", "精致",
    "完美", "过瘾", "不错", "棒", "值了", "好评", "经典", "回味",
]
NEG_WORDS = [
    "拖沓", "快进", "浪费时间", "失望", "尴尬", "逻辑混乱", "敷衍", "浮夸", "生硬", "出戏",
    "后悔", "太慢", "没讲清楚", "五毛", "老套", "烂片", "站不住脚", "差评", "生气", "浪费",
    "赶工", "说不通", "垫底", "无聊", "睡着", "没什么亮点", "平庸", "糟糕", "受不了", "差劲",
    "拉胯", "离谱", "硬伤", "难看", "劝退", "沉默",
]
NEGATORS = ["不", "没", "没有", "并不", "算不上", "不算", "毫无", "不太", "不够", "别"]
# 中性词（只用于词频展示，不参与打分）
NEU_WORDS = [
    "剧情", "表演", "台词", "特效", "节奏", "导演", "剧本", "画面", "配乐", "结尾",
    "故事", "演员", "镜头", "题材", "期待", "预告片", "两个小时", "中规中矩", "三星",
    "二刷", "五星", "电影", "段落", "人物", "动机", "细节", "情感",
]

# --------------------------------------------------------------------------- #
# 二、影评模板（{title} 片名，{genre} 主类型）
#    每类 12 条，句式、长度、用词各不相同，避免一眼看穿是模板
# --------------------------------------------------------------------------- #
POS_TPL = [
    "《{title}》真的太好看了，{genre}题材里少有的佳作，看完久久不能平静。",
    "冲着{genre}来的，没想到被剧情狠狠击中，{title}值得二刷。",
    "节奏紧凑，表演在线，{title}是今年看过最舒服的一部片。",
    "导演把细节抠得很细，画面和配乐都很出彩，强烈推荐{title}。",
    "本来没抱期待，结果一口气看完，{title}超出预期。",
    "{title}的情感处理很真诚，几个镜头直接看哭了。",
    "同类型片里{title}完成度很高，故事讲得干净利落。",
    "演员演技没得挑，{title}把人物立住了，很惊喜。",
    "画面质感绝了，{title}在{genre}里算上乘之作。",
    "剧情反转合理，伏笔埋得漂亮，{title}值得反复品味。",
    "陪家人一起看的，全家都说好，{title}很治愈。",
    "{title}的配乐一响起就入戏了，氛围感拉满。",
    "看完只想说：{title}太值了，票钱花得开心。",
    "难得一见的扎实剧本，{title}推荐给所有喜欢{genre}的朋友。",
]
NEG_TPL = [
    "《{title}》剧情拖沓，看到一半就想快进，浪费时间。",
    "{genre}拍成这样实在失望，{title}全程尴尬。",
    "冲着题材来的，结果{title}逻辑混乱，结尾尤其敷衍。",
    "表演浮夸，台词生硬，{title}看得我频频出戏。",
    "预告片剪得挺抓人，正片{title}完全是另一回事，很后悔。",
    "{title}节奏太慢，两个小时几乎什么都没讲清楚。",
    "特效五毛，剧情老套，{title}是标准的流水线烂片。",
    "期待了很久的{title}，结果人物动机都站不住脚，差评。",
    "看完很生气，{title}把好题材浪费了，不推荐。",
    "{title}的剧本像是赶工出来的，很多地方说不通。",
    "同类型里{title}算垫底的，画面还行但故事无聊。",
    "中途睡着两次，{title}实在没什么亮点。",
    "冲着{genre}来的，没想到被劝退，{title}全程尴尬。",
    "陪朋友看的{title}，散场后大家都沉默，很失望。",
]
NEU_TPL = [
    "《{title}》整体中规中矩，{genre}该有的元素都有。",
    "看完{title}，说不上好也说不上差，属于可看可不看。",
    "{title}的优点是工整，缺点是缺少起伏，评价一般。",
    "剧情推进比较平，{title}适合周末随便看看。",
    "{title}演员阵容整齐，但剧本发挥空间有限。",
    "作为{genre}片，{title}及格，谈不上惊艳。",
    "看完没什么特别印象，{title}算是标准商业片。",
    "{title}有些段落还行，有些段落平淡，总体三星。",
    "两小时的{title}，故事讲完了，也就仅此而已。",
    "朋友安利的{title}，看完觉得见仁见智。",
]
TAIL = {
    "正面": ["", "", " 强烈推荐。", " 值得二刷。", " 五星好评！", " 会再刷一遍。"],
    "负面": ["", "", " 不推荐。", " 差评。", " 浪费时间。", " 不会再看了。"],
    "中性": ["", "", " 三星吧。", " 一般般。", " 中规中矩。"],
}

# --------------------------------------------------------------------------- #
# 三、票房生成公式的参数（写在 DEMO_NOTE.txt 里，报告可原样引用）
# --------------------------------------------------------------------------- #
BO_FORMULA = {
    "intercept": -3.9,
    "log_votes": 0.90,
    "avg_rating": 0.50,
    "year": 0.020,
    "noise_sd": 0.35,
    "clip": [0.1, 2800.0],
}
GENRE_BONUS = {
    "Animation": 0.35, "Adventure": 0.25, "Action": 0.20, "Sci-Fi": 0.15,
    "Fantasy": 0.15, "Horror": 0.10, "Comedy": 0.05, "Thriller": 0.05,
    "Crime": 0.00, "Mystery": -0.05, "Romance": -0.05, "Drama": -0.15,
    "Musical": -0.20, "Western": -0.20, "Documentary": -0.60, "Film-Noir": -0.50,
}


# --------------------------------------------------------------------------- #
# 四、词典法情感打分
# --------------------------------------------------------------------------- #
def _find_all(text: str, word: str) -> list[int]:
    out, start = [], 0
    while True:
        i = text.find(word, start)
        if i < 0:
            return out
        out.append(i)
        start = i + len(word)


def _negated(text: str, i: int) -> bool:
    """命中词前面 3 个字里出现否定词 → 极性翻转（「不推荐」把正向的「推荐」翻成负向）。"""
    win = text[max(0, i - 3):i]
    return any(n in win for n in NEGATORS)


def score_text(text: str) -> tuple[float, str, int, int]:
    """返回 (情感分 -1~1, 标签, 正向命中数, 负向命中数)。"""
    pos = neg = 0
    for w in POS_WORDS:
        for i in _find_all(text, w):
            if _negated(text, i):
                neg += 1
            else:
                pos += 1
    for w in NEG_WORDS:
        for i in _find_all(text, w):
            if _negated(text, i):
                pos += 1
            else:
                neg += 1
    tot = pos + neg
    score = (pos - neg) / tot if tot else 0.0
    label = "正面" if score > 0.15 else ("负面" if score < -0.15 else "中性")
    return score, label, pos, neg


# --------------------------------------------------------------------------- #
# 五、主流程
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-votes", type=int, default=300, help="参与模拟的电影最少评价人数")
    ap.add_argument("--review-movies", type=int, default=300, help="生成影评的电影部数（按热度取）")
    args = ap.parse_args()

    spark = get_spark("demo-sentiment-boxoffice")
    banner("影评情感分析 + 票房预测（模拟数据演示）")

    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.feature import StandardScaler, VectorAssembler
    from pyspark.ml.regression import GBTRegressor, LinearRegression
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    # ---------------- 1. 真实底座：每部片的评价人数 / 均分 / 年份 / 类型 ---------------- #
    rt = spark.read.parquet(str(DATA_PARQUET / "ratings"))
    agg = (rt.groupBy("movie_id")
             .agg(F.count("*").alias("votes"),
                  F.round(F.avg("rating"), 4).alias("avg_rating"),
                  F.round(F.stddev_pop("rating"), 4).alias("std_rating"))
             .filter(F.col("votes") >= args.min_votes))

    mv = spark.read.parquet(str(DATA_PARQUET / "movies_genres"))
    titles = (mv.groupBy("movie_id", "title", "year")
                .agg(F.concat_ws("/", F.sort_array(F.collect_set("genre"))).alias("genres")))

    base = (agg.join(titles, "movie_id", "inner")
               .filter(F.col("year").isNotNull())
               .withColumn("year", F.col("year").cast("int"))
               .cache())
    n_base = base.count()
    print(f"  真实底座：{n_base:,} 部片（评价人数 ≥ {args.min_votes}）")

    base_pd = base.orderBy(F.desc("votes")).toPandas()
    print(f"  取热度前 {args.review_movies} 部生成模拟影评")

    # ---------------- 2. 生成模拟影评（文本 + 真值标签 + 用户评分） ---------------- #
    rnd = random.Random(SEED)
    rows: list[dict] = []
    rid = 0
    for _, m in base_pd.head(args.review_movies).iterrows():
        title = str(m["title"])
        genre = str(m["genres"]).split("/")[0]
        avg = float(m["avg_rating"])
        votes = int(m["votes"])
        n_rev = int(min(60, max(12, votes // 600)))
        # 三类评论的权重由真实均分驱动：均分高 → 正面多，均分低 → 负面多
        w_pos = math.exp((avg - 3.55) * 2.2)
        w_neg = math.exp(-(avg - 3.55) * 2.2) * 0.8
        w_neu = 0.55
        tot = w_pos + w_neg + w_neu
        labels = rnd.choices(["正面", "中性", "负面"], weights=[w_pos / tot, w_neu / tot, w_neg / tot], k=n_rev)
        for lab in labels:
            tpl = rnd.choice({"正面": POS_TPL, "负面": NEG_TPL, "中性": NEU_TPL}[lab])
            text = tpl.format(title=title, genre=genre) + rnd.choice(TAIL[lab])
            # 用户评分与真值标签一致：正面给 4~5 分，负面给 1~2 分，中性给 3 分
            if lab == "正面":
                r = rnd.choice([4.0, 4.5, 5.0, 5.0])
            elif lab == "负面":
                r = rnd.choice([1.0, 1.5, 2.0, 2.0])
            else:
                r = rnd.choice([2.5, 3.0, 3.0, 3.5])
            rid += 1
            rows.append({
                "review_id": rid, "movie_id": int(m["movie_id"]), "title": title,
                "year": int(m["year"]), "genres": str(m["genres"]),
                "user_rating": r, "true_label": lab, "text": text,
            })
    print(f"  生成模拟影评 {len(rows):,} 条（覆盖 {args.review_movies} 部片）")

    # ---------------- 3. Spark UDF 词典法打分 + 评估（对模板真值） ---------------- #
    sent_schema = T.StructType([
        T.StructField("score", T.DoubleType()),
        T.StructField("pred", T.StringType()),
        T.StructField("pos_hits", T.IntegerType()),
        T.StructField("neg_hits", T.IntegerType()),
    ])

    @F.udf(sent_schema)
    def sent_udf(text: str):
        return score_text(text)

    import pandas as pd

    rv = spark.createDataFrame(pd.DataFrame(rows))
    scored = (rv.withColumn("s", sent_udf("text"))
                .withColumn("score", F.round(F.col("s.score"), 4))
                .withColumn("pred", F.col("s.pred"))
                .withColumn("pos_hits", F.col("s.pos_hits"))
                .withColumn("neg_hits", F.col("s.neg_hits"))
                .drop("s")
                .cache())
    n_rev_total = scored.count()
    sc_pd = scored.toPandas()

    # 评估：模板真值 vs 词典法预测
    acc = float((sc_pd["pred"] == sc_pd["true_label"]).mean())
    f1s = []
    per_cls = {}
    for cls in ("正面", "负面", "中性"):
        tp = int(((sc_pd["pred"] == cls) & (sc_pd["true_label"] == cls)).sum())
        fp = int(((sc_pd["pred"] == cls) & (sc_pd["true_label"] != cls)).sum())
        fn = int(((sc_pd["pred"] != cls) & (sc_pd["true_label"] == cls)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        per_cls[cls] = (p, r, f)
        f1s.append(f)
    macro_f1 = sum(f1s) / len(f1s)

    # 影片级：平均情感分 vs 真实评分均值 的 Pearson 相关系数（模拟自洽性校验）
    movie_level = (scored.groupBy("movie_id", "title", "year")
                         .agg(F.count("*").alias("n_reviews"),
                              F.round(F.avg("score"), 4).alias("sent_score"),
                              F.round(F.avg(F.when(F.col("pred") == "正面", 1.0).otherwise(0.0)), 4).alias("pos_rate"))
                         .join(base.select("movie_id", "avg_rating", "votes"), "movie_id", "left")
                         .cache())
    corr = movie_level.stat.corr("sent_score", "avg_rating")
    n_movies_sent = movie_level.count()
    print(f"  词典法：准确率 {acc:.1%}，宏平均 F1 {macro_f1:.3f}")
    print(f"  影片级情感分与真实评分均值相关系数 r = {corr:.3f}")

    # ---------------- 4. 情感分析各表落盘 ---------------- #
    OUT_DEMO.mkdir(parents=True, exist_ok=True)
    w = "utf-8-sig"

    reviews_out = sc_pd[["review_id", "movie_id", "title", "year", "user_rating",
                         "true_label", "pred", "score", "pos_hits", "neg_hits", "text"]]
    reviews_out = reviews_out.rename(columns={"pred": "pred_label"})
    reviews_out.to_csv(OUT_DEMO / "sentiment_reviews.csv", index=False, encoding=w)

    lab_rate = sc_pd["pred"].value_counts(normalize=True).to_dict()
    summary = pd.DataFrame([{
        "n_reviews": n_rev_total,
        "n_movies": int(movie_level.count()),
        "pos_rate": round(float(lab_rate.get("正面", 0)), 4),
        "neu_rate": round(float(lab_rate.get("中性", 0)), 4),
        "neg_rate": round(float(lab_rate.get("负面", 0)), 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "avg_score": round(float(sc_pd["score"].mean()), 4),
        "corr_rating_score": round(float(corr), 4),
        "simulated": True,
    }])
    summary.to_csv(OUT_DEMO / "sentiment_summary.csv", index=False, encoding=w)

    # 各类型：把 reviews 的类型拆开（一部片可能多类型，按第一个类型统计即可，口径写在表头）
    first_genre = F.split(F.col("genres"), "/")[0]
    by_genre = (scored.withColumn("main_genre", first_genre)
                      .groupBy("main_genre")
                      .agg(F.count("*").alias("n_reviews"),
                           F.round(F.avg(F.when(F.col("pred") == "正面", 1.0).otherwise(0.0)), 4).alias("pos_rate"),
                           F.round(F.avg("score"), 4).alias("avg_score"))
                      .filter(F.col("n_reviews") >= 50)
                      .orderBy(F.desc("n_reviews"))
                      .toPandas())
    by_genre.to_csv(OUT_DEMO / "sentiment_by_genre.csv", index=False, encoding=w)

    by_year = (scored.groupBy("year")
                     .agg(F.count("*").alias("n_reviews"),
                          F.round(F.avg(F.when(F.col("pred") == "正面", 1.0).otherwise(0.0)), 4).alias("pos_rate"),
                          F.round(F.avg("score"), 4).alias("avg_score"))
                     .filter(F.col("n_reviews") >= 30)
                     .orderBy("year")
                     .toPandas())
    by_year.to_csv(OUT_DEMO / "sentiment_by_year.csv", index=False, encoding=w)

    movie_level.orderBy(F.desc("votes")).toPandas().to_csv(
        OUT_DEMO / "sentiment_movie.csv", index=False, encoding=w)

    # 词频：词典词 + 中性词，按出现次数排序（给词云用）
    word_rows = []
    texts = sc_pd["text"].tolist()
    for wd in POS_WORDS:
        c = sum(t.count(wd) for t in texts)
        if c:
            word_rows.append({"word": wd, "count": c, "polarity": "正面"})
    for wd in NEG_WORDS:
        c = sum(t.count(wd) for t in texts)
        if c:
            word_rows.append({"word": wd, "count": c, "polarity": "负面"})
    for wd in NEU_WORDS:
        c = sum(t.count(wd) for t in texts)
        if c:
            word_rows.append({"word": wd, "count": c, "polarity": "中性"})
    words_pd = pd.DataFrame(word_rows).sort_values("count", ascending=False)
    words_pd.to_csv(OUT_DEMO / "sentiment_words.csv", index=False, encoding=w)

    print(f"  [csv] output/demo/sentiment_*.csv 共 6 个")

    # ---------------- 5. 模拟票房：显式公式生成 ---------------- #
    import numpy as np

    rng = np.random.default_rng(SEED)
    pdf = base_pd.copy().reset_index(drop=True)
    bonus = []
    for gs in pdf["genres"]:
        bonus.append(max([GENRE_BONUS.get(g, 0.0) for g in str(gs).split("/")] or [0.0]))
    log_bo = (BO_FORMULA["intercept"]
              + BO_FORMULA["log_votes"] * np.log1p(pdf["votes"].to_numpy())
              + BO_FORMULA["avg_rating"] * (pdf["avg_rating"].to_numpy() - 3.5)
              + BO_FORMULA["year"] * (pdf["year"].to_numpy() - 1995)
              + np.asarray(bonus)
              + rng.normal(0, BO_FORMULA["noise_sd"], len(pdf)))
    pdf["boxoffice"] = np.clip(np.exp(log_bo), *BO_FORMULA["clip"]).round(1)
    print(f"  模拟票房：{len(pdf):,} 部片，中位数 {pdf['boxoffice'].median():.1f} 百万美元，"
          f"最高 {pdf['boxoffice'].max():.0f} 百万美元")

    # ---------------- 6. Spark MLlib 回归（均值基线 / 线性回归 / GBT） ---------------- #
    sdf = spark.createDataFrame(pdf[["movie_id", "title", "year", "genres", "votes",
                                     "avg_rating", "std_rating", "boxoffice"]])
    sdf = sdf.withColumn("log_votes", F.log1p("votes"))

    # 取样本量前 10 的类型做 one-hot
    top_genres = [r[0] for r in (base.withColumn("g", F.explode(F.split("genres", "/")))
                                     .groupBy("g").count()
                                     .orderBy(F.desc("count")).limit(10).collect())]
    for g in top_genres:
        col = "g_" + g.lower().replace("-", "_")
        sdf = sdf.withColumn(col, F.when(F.array_contains(F.split("genres", "/"), g), 1.0).otherwise(0.0))
    genre_cols = ["g_" + g.lower().replace("-", "_") for g in top_genres]
    feat_cols = ["log_votes", "avg_rating", "year", "std_rating"] + genre_cols

    assembler = VectorAssembler(inputCols=feat_cols, outputCol="raw_feat")
    scaler = StandardScaler(inputCol="raw_feat", outputCol="features",
                            withMean=True, withStd=True)
    sdf = assembler.transform(sdf)
    scaler_model = scaler.fit(sdf)
    sdf = scaler_model.transform(sdf).cache()

    train, test = sdf.randomSplit([0.8, 0.2], seed=SEED)
    n_train, n_test = train.count(), test.count()

    ev_rmse = RegressionEvaluator(labelCol="boxoffice", metricName="rmse")
    ev_mae = RegressionEvaluator(labelCol="boxoffice", metricName="mae")
    ev_r2 = RegressionEvaluator(labelCol="boxoffice", metricName="r2")

    def metrics_of(pred_col: str) -> tuple[float, float, float]:
        ev_rmse.setPredictionCol(pred_col)
        ev_mae.setPredictionCol(pred_col)
        ev_r2.setPredictionCol(pred_col)
        return (ev_rmse.evaluate(test_b), ev_mae.evaluate(test_b), ev_r2.evaluate(test_b))

    # 基线：训练集均值
    mean_bo = float(train.select(F.mean("boxoffice")).first()[0])
    test_b = test.withColumn("pred_mean", F.lit(mean_bo))

    lr = LinearRegression(featuresCol="features", labelCol="boxoffice",
                          regParam=0.0, elasticNetParam=0.0, maxIter=100)
    lr_model = lr.fit(train)
    test_b = lr_model.transform(test_b).withColumnRenamed("prediction", "pred_lr")

    gbt = GBTRegressor(featuresCol="features", labelCol="boxoffice",
                       maxIter=80, maxDepth=5, seed=SEED)
    gbt_model = gbt.fit(train)
    test_b = gbt_model.transform(test_b).withColumnRenamed("prediction", "pred_gbt")

    m_rows = []
    for name, col in (("基线-均值", "pred_mean"), ("线性回归", "pred_lr"), ("GBT 回归", "pred_gbt")):
        rmse, mae, r2 = metrics_of(col)
        m_rows.append({"model": name, "rmse": round(rmse, 2), "mae": round(mae, 2),
                       "r2": round(r2, 4)})
        print(f"  {name:<8} RMSE={rmse:8.2f}  MAE={mae:8.2f}  R²={r2:.4f}")
    metrics_pd = pd.DataFrame(m_rows)
    metrics_pd.to_csv(OUT_DEMO / "boxoffice_metrics.csv", index=False, encoding=w)

    # 特征系数（标准化后可直接比大小）
    coefs = list(lr_model.coefficients)
    coef_pd = (pd.DataFrame({"feature": feat_cols, "coef": [round(c, 4) for c in coefs]})
                 .assign(abscoef=lambda d: d["coef"].abs())
                 .sort_values("abscoef", ascending=False)
                 .drop(columns="abscoef"))
    coef_pd.to_csv(OUT_DEMO / "boxoffice_coef.csv", index=False, encoding=w)

    # 逐片明细：真实特征 + 模拟票房 + 测试集预测（训练集预测留空，散点图只用测试集）
    preds = test_b.select("movie_id", "pred_lr", "pred_gbt").toPandas()
    detail = pdf[["movie_id", "title", "year", "genres", "votes", "avg_rating", "boxoffice"]].copy()
    detail["split"] = "train"
    test_ids = set(preds["movie_id"].tolist())
    detail.loc[detail["movie_id"].isin(test_ids), "split"] = "test"
    detail = detail.merge(preds, on="movie_id", how="left")
    detail["pred_lr"] = detail["pred_lr"].round(1)
    detail["pred_gbt"] = detail["pred_gbt"].round(1)
    detail.sort_values("boxoffice", ascending=False).to_csv(
        OUT_DEMO / "boxoffice.csv", index=False, encoding=w)

    detail.sort_values("boxoffice", ascending=False).head(20).to_csv(
        OUT_DEMO / "boxoffice_top.csv", index=False, encoding=w)

    # ---------------- 7. 说明文件 ---------------- #
    note = f"""\
模拟数据说明（影评情感分析 / 票房预测）
============================================================
重要：output/demo/ 下的数据是【模拟生成】的，不是真实采集的。

为什么模拟
  MovieLens ml-25m 只有「用户-电影-评分-时间戳」和标签，没有评论文本，
  也没有票房字段。这两个板块在真实项目里需要猫眼/豆瓣这类爬虫数据源，
  本项目没有采集，因此用模拟数据演示方法流程。

哪些是真的、哪些是模拟的
  真实：每部片的评价人数、平均评分、标准差、上映年份、类型（ml-25m 聚合）
  模拟：评论文本（模板+词典拼装）、用户评分、票房金额
  真实计算：词典法情感打分、准确率/宏平均 F1（对模板真值）、
            影片级情感分与真实评分的 Pearson 相关系数、
            线性回归 / GBT 的 RMSE、MAE、R²（在模拟票房上）

影评生成规则
  每部片评论条数 n = clamp(votes/600, 12, 60)，取热度前 {args.review_movies} 部；
  正/中/负三类权重：w_pos = exp((avg-3.55)*2.2)，w_neg = 0.8*exp(-(avg-3.55)*2.2)，w_neu = 0.55
  → 真实评分高的片正面评论更多，因此情感分与真实评分应正相关（实测 r = {corr:.3f}）。
  文本由 14 条正面 / 14 条负面 / 10 条中性模板填充片名与主类型生成。

票房生成公式（单位：百万美元）
  ln(票房) = {BO_FORMULA['intercept']} + {BO_FORMULA['log_votes']}*ln(1+评价人数)
             + {BO_FORMULA['avg_rating']}*(平均分-3.5) + {BO_FORMULA['year']}*(年份-1995)
             + 类型加成 + N(0, {BO_FORMULA['noise_sd']})
  类型加成（一部片多类型时取最大值）：Animation +0.35, Adventure +0.25, Action +0.20,
            Sci-Fi/Fantasy +0.15, Horror +0.10, Comedy/Thriller +0.05, Crime 0,
            Mystery/Romance -0.05, Drama -0.15, Musical/Western -0.20,
            Film-Noir -0.50, Documentary -0.60
  截断到 [{BO_FORMULA['clip'][0]}, {BO_FORMULA['clip'][1]}] 百万美元。

怎么解释 R²
  票房是我们用上面这个公式造出来的，模型再去把它学回来，所以 R² 高只说明
  「线性关系能被学到」，不能当成真实票房预测精度。答辩时照这句话说。
  同理，情感分析准确率 {acc:.1%} 是「词典法 vs 模板真值」的一致率，不是人工标注准确率。

文件清单
  sentiment_reviews.csv   逐条影评（true_label 模板真值 / pred_label 词典法预测 / score 情感分）
  sentiment_summary.csv   总体指标（含 simulated=true）
  sentiment_by_genre.csv  按主类型（每部片取第一个类型）统计
  sentiment_by_year.csv   按上映年份统计（评论数 ≥ 30 的年份）
  sentiment_movie.csv     每部片：真实均分、评论数、平均情感分、正面率
  sentiment_words.csv     情感词频（正面/负面/中性）
  boxoffice.csv           每部片：特征 + 模拟票房 + split + 测试集预测 pred_lr / pred_gbt
  boxoffice_metrics.csv   三模型指标（基线-均值 / 线性回归 / GBT 回归）
  boxoffice_coef.csv      线性模型标准化系数（特征重要性）
  boxoffice_top.csv       模拟票房 Top 20

运行：python src/07_demo_sentiment_boxoffice.py（约 1~2 分钟）
"""
    (OUT_DEMO / "DEMO_NOTE.txt").write_text(note, encoding="utf-8")
    print("  [txt] output/demo/DEMO_NOTE.txt")

    spark.stop()
    banner("完成：output/demo/ 下 10 个文件")
    print(f"  影评 {n_rev_total:,} 条 / 电影 {n_movies_sent:,} 部 / 票房样本 {len(pdf):,} 部"
          f"（训练 {n_train:,} / 测试 {n_test:,}）")


if __name__ == "__main__":
    main()
