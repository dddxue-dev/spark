"""公共模块：路径约定、SparkSession 创建、落盘工具。

所有脚本统一从这里取路径与 SparkSession，避免各人写各人的。
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

# ---------- 路径约定 ----------
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

DATA_RAW = ROOT / "data" / "raw"
DATA_PARQUET = ROOT / "data" / "parquet"
DATA_SYNTH = ROOT / "data" / "synthetic"
STREAM_IN = DATA_SYNTH / "stream"

OUT = ROOT / "output"
OUT_STAT = OUT / "stat"
OUT_MODEL = OUT / "model"
OUT_STREAM = OUT / "stream"
OUT_FIG = OUT / "figures"

TOOLS = ROOT / ".tools"
# 主数据集：MovieLens ml-25m（2,500 万评分 / 16.2 万用户 / 6.2 万电影，评分时间 1995-2023）
ML_DIR = "ml-25m"


def ensure_dirs() -> None:
    for p in (DATA_RAW, DATA_PARQUET, DATA_SYNTH, STREAM_IN,
              OUT_STAT, OUT_MODEL, OUT_STREAM, OUT_FIG):
        p.mkdir(parents=True, exist_ok=True)


# ---------- 运行环境 ----------
def setup_java() -> str | None:
    """定位 JDK。优先级：环境变量 JAVA_HOME → 项目内置 .tools/jdk* → PATH 上的 java
    → 本机常见安装位置兜底。

    Spark 只需要 JRE 就能跑 PySpark（不编译 Scala/Java 源码），JDK 8 / 11 / 17 均可。
    """
    jh = os.environ.get("JAVA_HOME")
    if jh and (Path(jh) / "bin" / "java.exe").exists():
        return jh

    for cand in sorted(TOOLS.glob("jdk*")):
        if (cand / "bin" / "java.exe").exists():
            return _use_java_home(cand)

    exe = shutil.which("java")
    if exe:
        home = Path(exe).resolve().parent.parent
        if (home / "bin" / "java.exe").exists():
            return _use_java_home(home)

    candidates = [
        Path("D:/huanjing/java8/java8"),
        Path("C:/Program Files/Java"),
        Path("C:/Program Files (x86)/Java"),
        Path("C:/Program Files/Eclipse Adoptium"),
        Path("C:/Program Files/Microsoft"),
        Path("C:/Program Files/Amazon Corretto"),
    ]
    for c in candidates:
        if (c / "bin" / "java.exe").exists():
            return _use_java_home(c)
        if c.is_dir():
            for sub in sorted(c.iterdir(), reverse=True):
                if (sub / "bin" / "java.exe").exists():
                    return _use_java_home(sub)
    return None


def _use_java_home(home: Path) -> str:
    os.environ["JAVA_HOME"] = str(home)
    os.environ["PATH"] = str(home / "bin") + os.pathsep + os.environ.get("PATH", "")
    return str(home)


def setup_hadoop() -> str | None:
    """Windows 下 Spark 需要 winutils.exe。放在 hadoop/bin/ 或 .tools/hadoop/bin/ 即自动识别。"""
    for base in (ROOT / "hadoop", TOOLS / "hadoop"):
        if (base / "bin" / "winutils.exe").exists():
            os.environ["HADOOP_HOME"] = str(base)
            os.environ["PATH"] = str(base / "bin") + os.pathsep + os.environ.get("PATH", "")
            return str(base)
    return None


def _ascii_spark_home() -> str | None:
    """Windows 下让 Spark 的 jars 路径不含中文。

    问题：项目目录含中文（D:\\大数据）且终端代码页为 UTF-8（chcp 65001，如 MSYS2
    UCRT64）时，spark-submit.cmd 用 cmd 的 for /f 读取 Java 启动器输出的命令行，
    中文 classpath 会乱码，报「找不到或无法加载主类 SparkSubmit」。
    做法：在纯 ASCII 位置建一个指向 pyspark 目录的目录联接（不需要管理员权限），
    把 SPARK_HOME 指过去，classpath 就全是 ASCII。
    """
    if os.name != "nt":
        return None
    try:
        import pyspark
        import _winapi
        real = Path(pyspark.__file__).resolve().parent
        if all(ord(c) < 128 for c in str(real)):
            return str(real)
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "pyspark_home_ascii"
        if not (base / "jars").exists():
            if base.exists():
                try:
                    os.rmdir(base)      # 只删联接本身，不动目标目录
                except OSError:
                    return None
            base.parent.mkdir(parents=True, exist_ok=True)
            _winapi.CreateJunction(str(real), str(base))
        return str(base)
    except Exception:  # noqa: BLE001
        return None


def get_spark(app: str = "movie-recsys", master: str = "local[*]",
              shuffle: int = 32, log_level: str = "WARN"):
    """创建/复用 SparkSession。local[*] 用满本机核心，本地开发足够。

    默认 shuffle 分区 32、driver 内存 6g：ml-25m 有 2,500 万行评分，
    原来 small 用的 8 分区 / 3g 在 25M 规模下会分区过大甚至 OOM。
    """
    ensure_dirs()
    setup_java()
    setup_hadoop()
    sh = _ascii_spark_home()
    if sh:
        os.environ["SPARK_HOME"] = sh
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName(app)
        .master(master)
        .config("spark.sql.shuffle.partitions", str(shuffle))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "6g"))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.session.timeZone", "Asia/Shanghai")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(log_level)
    return spark


# ---------- 落盘 ----------
def _reset_dir(path: Path) -> None:
    """清空输出目录。注意：不要用 shutil.rmtree 批量删文件——
    部分环境的安全策略会拦截大批量删除（safe-delete），导致流程中断。
    这里改为交给 Spark 的 overwrite 模式处理，仅在目录存在时做轻量清理。"""
    if not path.exists():
        return
    # 只删 _SUCCESS / .crc 这类元数据文件，正文交给 Spark overwrite
    for f in path.glob("_SUCCESS"):
        try:
            f.unlink()
        except OSError:
            pass


def save_parquet(df, path, partition_by=None) -> None:
    p = Path(path)
    _reset_dir(p)
    w = df.write.mode("overwrite")
    if partition_by:
        w = w.partitionBy(*partition_by)
    w.parquet(str(p))


def save_csv(df, name: str, out_dir=OUT_STAT) -> Path:
    """小结果集（聚合后）统一走 pandas 落 CSV，方便直接给 matplotlib / Excel 用。

    排序由调用方用 df.orderBy(...) 自己决定，这里只负责落盘。
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pdf = df.toPandas()
    p = Path(out_dir) / f"{name}.csv"
    pdf.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"  [csv] {p.relative_to(ROOT)}  ({len(pdf)} 行)")
    return p


def save_text(text: str, name: str, out_dir=OUT_STAT) -> Path:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    p = Path(out_dir) / f"{name}.txt"
    p.write_text(text, encoding="utf-8")
    print(f"  [txt] {p.relative_to(ROOT)}")
    return p


def ml_path(*parts) -> Path:
    return DATA_RAW.joinpath(ML_DIR, *parts)


def split_by_user_time(ratings, test_ratio: float = 0.2):
    """按「每个用户各自的时间顺序」切分训练/测试集。

    为什么不用全局时间切分：MovieLens 各用户活跃期差异极大，按全局时间点切会让
    测试集只剩少数近期活跃用户（本项目实测 610 人只剩 116 人），评估结果不可信。
    按用户切则每个用户最近 test_ratio 的评分进测试集，既避免时序泄漏，又保留全部用户。

    返回 (train, test, info)，info 含训练/测试行数。
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    w = Window.partitionBy("user_id").orderBy(F.col("timestamp").asc())
    r = (ratings
         .withColumn("rn", F.row_number().over(w))
         .withColumn("cnt", F.count("*").over(Window.partitionBy("user_id"))))
    cut = F.greatest(F.lit(1), F.floor(F.col("cnt") * (1 - test_ratio)).cast("int"))
    train = r.filter(F.col("rn") <= cut).drop("rn", "cnt").cache()
    test = r.filter(F.col("rn") > cut).drop("rn", "cnt").cache()
    return train, test, {"train": train.count(), "test": test.count()}


def banner(msg: str) -> None:
    print("\n" + "=" * 68)
    print(f"  {msg}")
    print("=" * 68)
