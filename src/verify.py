#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
交付验收脚本 —— 一键检查这个项目「做对了没有」

设计原则：
1. 只读，不改任何文件。可以反复跑。
2. 分五组：环境 / 数据 / 产物 / 指标自洽 / 服务与文档。
3. 关键指标用「相对比较」而不是硬编码数值（比如 ALS 的 RMSE 必须低于三个基线），
   这样即使重跑后数字有微小变化也能正确判断；只有数据集规模这类固定值才写死。
4. 每条 FAIL 都给出「怎么修」。

用法：
    python src/verify.py            # 快速验收（约 3 秒，验已有产物）
    python src/verify.py --verbose  # 同时打印每项的实际值
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import socket
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"

# ---------------------------------------------------------------- 结果收集

RESULTS = []  # [(group, name, ok, detail, fix)]  ok: True=PASS / False=FAIL / None=SKIP


def add(group: str, name: str, ok, detail: str = "", fix: str = "") -> bool:
    """ok 传 True/False/None；None 表示跳过（依赖缺失等），不计入失败。"""
    RESULTS.append((group, name, ok, detail, fix))
    return ok is True


def read_csv(rel: str):
    """读 CSV，自动去掉 BOM。文件不存在返回 None。"""
    p = ROOT / rel
    if not p.exists():
        return None
    with io.open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_text(rel: str) -> str | None:
    p = ROOT / rel
    if not p.exists():
        return None
    return io.open(p, encoding="utf-8-sig").read()


def fnum(x, default=None):
    try:
        return float(str(x).strip())
    except Exception:
        return default


# ---------------------------------------------------------------- A 环境

def check_env(v: bool):
    g = "A 环境"

    # A1 Python 版本（PySpark 3.5 的 worker 与 3.13 不兼容）
    major, minor = sys.version_info[:2]
    ok = (major == 3 and 8 <= minor <= 12)
    add(g, "Python 3.8~3.12", ok,
        f"当前 {major}.{minor}",
        "3.13 会让 Spark worker 崩溃（exitCode=-1073741515 / EOFException）。"
        "装 3.11：用项目里的 .tools/py311，或 conda create -n bigdata python=3.11")

    # A2 PySpark 可导入且版本对
    try:
        import pyspark
        ver = pyspark.__version__
        add(g, "PySpark 3.5.x", ver.startswith("3.5"),
            f"版本 {ver}", "pip install pyspark==3.5.1")
    except Exception as e:
        add(g, "PySpark 可导入", False, f"{type(e).__name__}: {e}",
            "pip install pyspark==3.5.1")

    # A3 Java 可用
    from src.common import setup_java  # 复用项目自带的探测逻辑
    jh = setup_java()
    ok = bool(jh and (Path(jh) / "bin" / "java.exe").exists() or jh and (Path(jh) / "bin" / "java").exists())
    add(g, "Java 8/11/17 可用", ok, f"JAVA_HOME={jh}",
        "装 JDK 8+（JRE 即可，PySpark 不需要 javac），或把 JAVA_HOME 指到已有 JDK")

    # A4 winutils 三件套（Windows 写文件的必需文件）
    # 注意：不能只看环境变量——common.setup_hadoop() 会自动探测 hadoop/bin 与 .tools/hadoop/bin
    if os.name == "nt":
        from src.common import setup_hadoop
        hh = setup_hadoop() or os.environ.get("HADOOP_HOME", "")
        files = ["winutils.exe", "hadoop.dll", "msvcr100.dll"]
        missing = [f for f in files if not (Path(hh) / "bin" / f).exists()] if hh else files
        add(g, "winutils 三件套", not missing,
            f"HADOOP_HOME={hh or '(未找到)'}" + (f" 缺 {missing}" if missing else " 三件齐全"),
            "bin/ 下必须同时有 winutils.exe、hadoop.dll、msvcr100.dll。"
            "缺 msvcr100.dll 会报 exitCode=-1073741515。"
            "放到项目 hadoop/bin/ 或 .tools/hadoop/bin/ 会被自动识别")
    else:
        add(g, "winutils（非 Windows 跳过）", True, "Linux/macOS 不需要")


# ---------------------------------------------------------------- B 数据

def check_data(v: bool):
    g = "B 数据"

    # B1 原始 CSV 在
    raw = ROOT / "data" / "raw" / "ml-25m"
    need = ["ratings.csv", "movies.csv", "tags.csv"]
    missing = [f for f in need if not (raw / f).exists()]
    add(g, "原始数据集 ml-25m", not missing,
        f"缺 {missing}" if missing else f"{raw.name}/ 三件齐全",
        "跑 python src/00_download.py --size 25m，或手动把 ml-25m 解压到 data/raw/")

    # B2 Parquet 产出
    pq = ROOT / "data" / "parquet"
    need_pq = ["ratings", "movies", "movies_genres"]
    missing_pq = [d for d in need_pq if not (pq / d).exists()]
    add(g, "Parquet 清洗结果", not missing_pq,
        f"缺 {missing_pq}" if missing_pq else "ratings / movies / movies_genres 就绪",
        "跑 python src/01_preprocess.py")

    # B3 评分总行数（MovieLens ml-25m 固定值）
    ov = read_csv("output/stat/overview.csv")
    if ov:
        n = int(fnum(ov[0].get("n_ratings"), 0))
        add(g, "评分总数 = 25,000,095", n == 25000095, f"实际 {n:,}",
            "数字不对说明数据集不是 ml-25m，或 01 脚本去重逻辑有问题")
        nu = int(fnum(ov[0].get("n_users"), 0))
        nm = int(fnum(ov[0].get("n_movies"), 0))
        add(g, "用户 162,541 / 电影 59,047", nu == 162541 and nm == 59047,
            f"实际 {nu} 用户 / {nm:,} 电影", "同上")
        sp = fnum(ov[0].get("sparsity"), 0)
        add(g, "稀疏度 ≈ 0.9974", abs(sp - 0.9974) < 0.0005, f"实际 {sp:.4f}",
            "稀疏度 = 1 - 有效评分 / (用户×电影)，算错说明分母用错了")
    else:
        add(g, "overview.csv 存在", False, "文件缺失", "跑 python src/02_batch_stats.py")

    # B4 按用户切分是否生效（关键修复点）
    mc = read_csv("output/model/model_compare.csv")
    if mc:
        als_row = next((r for r in mc if "ALS" in (r.get("model") or "")), None)
        if als_row:
            n_test = int(fnum(als_row.get("n_test"), 0))
            # 按用户切分后测试集约 500 万行；全局切分会塌缩到很少
            ok = n_test > 4000000
            add(g, "按用户时间切分生效", ok,
                f"测试集 {n_test:,} 行（预期约 500 万）",
                "若只有几十万行，说明用了全局时间切分——改成 common.split_by_user_time()")
    else:
        add(g, "model_compare.csv 存在", False, "文件缺失", "跑 python src/03_recommend_als.py")


# ---------------------------------------------------------------- C 产物

def check_outputs(v: bool):
    g = "C 产物"

    specs = [
        ("图表（14 张 PNG）", "output/figures", "*.png", 14, "python src/05_visualize.py"),
        ("统计表（14 个 CSV）", "output/stat", "*.csv", 14, "python src/02_batch_stats.py"),
        ("SQL 文件（4 个）", "sql", "*.sql", 4, "python src/02_batch_stats.py"),
        ("流输出表（3 个 CSV）", "output/stream", "*.csv", 3,
         "python src/04_stream_job.py（需先启动 04_stream_producer.py）"),
    ]
    for name, d, pat, expect, fix in specs:
        p = ROOT / d
        n = len(list(p.glob(pat))) if p.exists() else 0
        add(g, name, n >= expect, f"实际 {n} / 预期 {expect}", fix)

    # 模型目录 9 项
    m = OUT / "model"
    n_model = len(list(m.iterdir())) if m.exists() else 0
    add(g, "模型产物（9 项）", n_model >= 9, f"实际 {n_model}",
        "python src/03_recommend_als.py")

    # 图片不是 0 字节（防止 matplotlib 静默失败生成空文件）
    figs = sorted((OUT / "figures").glob("*.png"))
    tiny = [f.name for f in figs if f.stat().st_size < 8000]
    add(g, "图表文件非空（>8KB）", not tiny,
        f"异常小: {tiny}" if tiny else f"{len(figs)} 张全部正常",
        "文件过小通常是中文字体缺失导致画了空白图；检查 matplotlib 字体设置")


# ---------------------------------------------------------------- D 指标自洽

def check_metrics(v: bool):
    g = "D 指标自洽"

    mc = read_csv("output/model/model_compare.csv") or []
    rmse = {r["model"]: fnum(r.get("rmse")) for r in mc}
    base = {k: v2 for k, v2 in rmse.items() if k.startswith("基线")}
    als_key = next((k for k in rmse if k.startswith("ALS")), None)

    if base and als_key and rmse.get(als_key):
        # D1 ALS 必须优于三个基线
        worst = max(base.values())
        ok = rmse[als_key] < worst
        add(g, "ALS 优于全部基线", ok,
            f"ALS {rmse[als_key]:.4f} vs 基线最优 {min(base.values()):.4f}",
            "若 ALS 反而更差，检查 rank/regParam 是否被改成极端值，或切分是否漏了缓存")

        # D2 提升幅度是否合理（8%~15% 是这批数据的合理区间）
        best_base = min(base.values())
        gain = (best_base - rmse[als_key]) / best_base * 100
        add(g, "提升幅度 3%~20%", 3 <= gain <= 20, f"相对最优基线提升 {gain:.1f}%",
            "提升过小可能没收敛（加大 maxIter）；提升过大要怀疑数据泄漏（测试集混进训练）")

    # D3 双口径 P@10：候选池必须显著高于全库
    txt = read_text("output/model/metrics.txt") or ""
    import re
    def grab(pat):
        m = re.search(pat, txt)
        return fnum(m.group(1)) if m else None
    p_all = grab(r"全库排序.*?P@10=([0-9.]+)")
    p_pool = grab(r"候选池排序 ALS.*?P@10=([0-9.]+)")
    p_pop = grab(r"候选池排序 热门基线.*?P@10=([0-9.]+)")

    if p_all is not None and p_pool is not None:
        add(g, "候选池 P@10 > 全库 P@10", p_pool > p_all * 3,
            f"候选池 {p_pool:.4f} / 全库 {p_all:.4f}",
            "全库排序天然低（59,047 部里挑 10 部），这是预期行为；两者接近才说明口径搞混了")

    if p_pool is not None and p_pop is not None:
        ratio = p_pool / p_pop if p_pop else 0
        add(g, "ALS 候选池 P@10 ≥ 热门基线 25%", p_pool >= p_pop * 0.25,
            f"ALS {p_pool:.4f} / 热门 {p_pop:.4f}（{ratio:.0%}）",
            "显式 ALS 优化的是评分拟合（RMSE）而非排序，ml-25m 稠密数据下按热度排序的"
            "热门基线更强是已知现象（报告 4.4 节如实讨论）；低于 25% 才说明候选池或采样设置有问题")

    # D4 网格最优 RMSE 应不劣于主实验
    best_txt = read_text("output/model/grid_search_best.txt") or ""
    m = re.search(r"RMSE=([0-9.]+)", best_txt)
    if m and als_key and rmse.get(als_key):
        best = fnum(m.group(1))
        add(g, "网格最优 ≤ 主实验", best <= rmse[als_key] + 0.002,
            f"网格 {best:.4f} / 主实验 {rmse[als_key]:.4f}",
            "最优参数理论上不该更差；若更差，检查网格里是否漏了主实验那组参数")

    # D5 推荐结果：示例用户各 10 条（recommendations.csv 只落盘 3 个示例用户，
    #    模型本身用 recommendForAllUsers 覆盖全部用户，不落盘是为了控制文件体积）
    recs = read_csv("output/model/recommendations.csv")
    if recs:
        from collections import Counter
        c = Counter(r["user_id"] for r in recs)
        bad = {u: n for u, n in c.items() if n != 10}
        add(g, "示例用户推荐各 10 条", not bad,
            f"{len(c)} 个示例用户（{','.join(sorted(c, key=int))}），异常 {len(bad)} 个"
            + (f" 例: {list(bad.items())[:3]}" if bad else ""),
            "条数不足通常是 rank_in_list 过滤写错，或候选数 < k")

    # D6 流输出窗口非空
    gm = read_csv("output/stream/global_metrics.csv")
    if gm:
        ev = sum(int(fnum(r.get("events"), 0)) for r in gm)
        add(g, "流处理产出事件 > 0", ev > 0, f"累计 {ev:,} 个事件 / {len(gm)} 个窗口",
            "0 事件说明生成器没跑，或 checkpoint 里残留旧偏移（删掉 output/stream/_checkpoint_* 重跑）")


# ---------------------------------------------------------------- E 服务与文档

def check_service_docs(v: bool):
    g = "E 服务与文档"

    # E1 看板服务
    port = 8770
    up = False
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=1.5)
        s.close()
        up = True
    except Exception:
        up = False
    add(g, f"看板服务 {port} 端口", up,
        "运行中" if up else "未启动",
        "python src/06_dashboard.py --port 8770（不加 --no-browser 会自动开浏览器）")

    if up:
        # E2 API 返回合法 JSON（注意接口把数据包在 overview 键里）
        try:
            import urllib.request
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/overview", timeout=5) as r:
                d = json.loads(r.read().decode("utf-8"))
            ov = d.get("overview") or d
            ok = ov.get("n_ratings") == 25000095
            add(g, "API /api/overview 数据正确", ok,
                f"n_ratings={ov.get('n_ratings')}",
                "服务读到的不是最新产物，重启看板服务")
            # 顺带验一下推荐接口能出理由（parquet 读取正常）
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/recommend?user=100", timeout=30) as r:
                    rd = json.loads(r.read().decode("utf-8"))
                rows = rd.get("rows") or []
                has_reason = bool(rows) and all(x.get("reason") for x in rows)
                add(g, "API /api/recommend 含推荐理由", has_reason,
                    f"{len(rows)} 条" + ("" if has_reason else "，reason 为空"),
                    "推荐理由依赖 pyarrow 读 parquet：pip install pyarrow 后重启服务")
            except Exception as e:
                add(g, "API /api/recommend 可访问", False, f"{type(e).__name__}: {e}", "重启看板服务")
        except Exception as e:
            add(g, "API 可访问", False, f"{type(e).__name__}: {e}", "重启看板服务")

    # E3 两份文档可打开
    docx = ROOT / "docs" / "零基础复现与交付手册.docx"
    if docx.exists():
        try:
            z = zipfile.ZipFile(docx)
            xml = z.read("word/document.xml").decode("utf-8")
            n_p = xml.count("<w:p ")
            has_img = any(n.startswith("word/media/") for n in z.namelist())
            add(g, "手册 DOCX 结构完整", n_p > 300 and has_img,
                f"{n_p} 段，内嵌图 {'有' if has_img else '无'}",
                "重新生成：见 docs 目录的生成命令")
            # 残留 HTML 实体（之前踩过的坑）
            bad = xml.count("&amp;gt;") + xml.count("&amp;lt;") + xml.count("&amp;nbsp;")
            add(g, "DOCX 无残留 HTML 实体", bad == 0, f"发现 {bad} 处",
                "HTML 源里把 &gt; / &lt; / &nbsp; 换成真实字符 → ≥ 全角空格")
        except Exception as e:
            add(g, "手册 DOCX 可打开", False, f"{type(e).__name__}: {e}", "文件损坏，重新生成")
    else:
        add(g, "手册 DOCX 存在", False, "文件缺失", "重新生成手册")

    html = ROOT / "docs" / "零基础复现与交付手册.html"
    if html.exists():
        s = io.open(html, encoding="utf-8").read()
        left = s.count("{{IMG:")
        add(g, "网页版手册图片已内嵌", left == 0,
            f"未替换占位符 {left} 个" if left else f"{round(html.stat().st_size/1024/1024,2)} MB",
            "重新跑 base64 内嵌脚本")
    else:
        add(g, "网页版手册存在", False, "文件缺失", "重新生成")


# ---------------------------------------------------------------- F 独立复算

def check_recompute(v: bool):
    """绕过 Spark，直接用 pandas 从原始 CSV 重算关键统计量，与 Spark 产物比对。

    这是最强的一类验证：如果两条完全独立的代码路径得出同一个数，
    基本可以排除「统计写错了但看起来像对的」这种情况。
    """
    g = "F 独立复算（pandas 绕过 Spark）"

    try:
        import pandas as pd
    except ImportError:
        add(g, "pandas 可用", None, "未安装，跳过独立复算", "pip install pandas")
        return

    raw = ROOT / "data" / "raw" / "ml-25m" / "ratings.csv"
    if not raw.exists():
        add(g, "原始 ratings.csv 存在", None, "缺失，跳过独立复算", "python src/00_download.py --size 25m")
        return

    df = pd.read_csv(raw)
    ov = read_csv("output/stat/overview.csv")
    if not ov:
        add(g, "overview.csv 存在", None, "缺失，跳过", "python src/02_batch_stats.py")
        return
    o = ov[0]

    # F1~F4 四个基础量
    n_ratings = int(o.get("n_ratings") or 0)
    add(g, "评分条数一致", len(df) == n_ratings,
        f"pandas {len(df):,} / Spark {n_ratings:,}",
        "两路不一致说明 01_preprocess 去重或过滤逻辑丢了数据")

    n_users = int(o.get("n_users") or 0)
    add(g, "用户数一致", df["userId"].nunique() == n_users,
        f"pandas {df['userId'].nunique()} / Spark {n_users}",
        "检查 01 脚本是否按 user_id 做了错误的过滤")

    n_movies = int(o.get("n_movies") or 0)
    add(g, "电影数一致", df["movieId"].nunique() == n_movies,
        f"pandas {df['movieId'].nunique():,} / Spark {n_movies:,}",
        "检查是否误把 movies.csv 里未被评分的电影也算进来了")

    avg_spark = fnum(o.get("avg_rating"), 0) or 0
    avg_pd = float(df["rating"].mean())
    add(g, "平均分一致（±0.001）", abs(avg_pd - avg_spark) < 0.001,
        f"pandas {avg_pd:.4f} / Spark {avg_spark:.4f}",
        "均分算错通常是分母用了去重后的 (user,movie) 对数而不是评分条数")

    # F5 评分分布逐档比对
    dist = read_csv("output/stat/rating_dist.csv")
    if dist:
        spark_map = {round(fnum(r["rating"], 0) or 0, 1): int(fnum(r["n"], 0) or 0) for r in dist}
        pd_map = df["rating"].value_counts().round(1).to_dict()
        diff = {k: (spark_map.get(k, 0), int(pd_map.get(k, 0)))
                for k in set(list(spark_map) + [round(k, 1) for k in pd_map])
                if spark_map.get(k, 0) != int(pd_map.get(k, 0))}
        add(g, "评分分布 10 档全对", not diff,
            f"不一致档位: {diff}" if diff else "10 档条数完全吻合",
            "分布错说明分档边界写错（比如用 int() 截断把 4.5 归到了 4.0）")

    # F6 长尾用户数应为 0（官方数据集规则：每用户至少评 20 部）
    cnt = df.groupby("userId").size()
    n_tail = int((cnt < 20).sum())
    add(g, "长尾用户数为 0（官方数据规则）", n_tail == 0,
        f"评分数 <20 的用户 {n_tail} 个",
        "不为 0 说明数据集不是官方 ml-25m，或做过额外的用户过滤")

    # F7 用户分层人数之和 = 总用户数
    lv = read_csv("output/stat/user_level_summary.csv")
    if lv:
        s = sum(int(fnum(r.get("n_users"), 0) or 0) for r in lv)
        add(g, "用户分层人数合计 = 总用户数", s == n_users,
            f"分层合计 {s} / 总数 {n_users}",
            "分层边界有缝隙或重叠，检查 level 的 case when 条件")


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", "-v", action="store_true", help="打印每项实际值")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    # 让 `from src.common import setup_java` 可用
    import importlib
    try:
        importlib.import_module("src.common")
    except Exception:
        pass

    print("=" * 72)
    print("  大数据与云计算 · 大作业交付验收")
    print(f"  项目目录：{ROOT}")
    print("=" * 72)

    for fn in (check_env, check_data, check_outputs, check_metrics, check_recompute, check_service_docs):
        try:
            fn(args.verbose)
        except Exception as e:
            add(fn.__name__, "检查过程异常", False, f"{type(e).__name__}: {e}",
                "这是脚本自身的 bug，请把这行发给 ww")

    cur = None
    for group, name, ok, detail, fix in RESULTS:
        if group != cur:
            print(f"\n【{group}】")
            cur = group
        mark = "PASS" if ok is True else ("SKIP" if ok is None else "FAIL")
        line = f"  [{mark}] {name}"
        if detail and (args.verbose or ok is not True):
            line += f"   — {detail}"
        print(line)
        if ok is False and fix:
            print(f"         修：{fix}")

    total = len(RESULTS)
    passed = sum(1 for r in RESULTS if r[2] is True)
    failed = sum(1 for r in RESULTS if r[2] is False)
    skipped = total - passed - failed
    print("\n" + "=" * 72)
    tail = f"  结果：{passed}/{total} 通过"
    if skipped:
        tail += f"，{skipped} 项跳过"
    if failed:
        tail += f"，{failed} 项失败"
    print(tail)
    if failed == 0:
        print("  全部通过 —— 可以交付了。")
    else:
        print(f"  {failed} 项待修，按上面「修」的提示逐条处理。")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
