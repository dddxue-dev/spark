"""步骤 0：环境自检。只检查，不安装。

用法：python src/00_check_env.py
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C

OK, WARN, BAD = "[OK]  ", "[WARN]", "[FAIL]"


def check_python():
    v = sys.version_info
    if v < (3, 8):
        return BAD, f"Python {v.major}.{v.minor}.{v.micro} 过低，需 >= 3.8"
    if v >= (3, 13):
        return WARN, f"Python {v.major}.{v.minor}.{v.micro} 偏新，PySpark 3.5 官方支持到 3.12，可跑但非最优"
    return OK, f"Python {v.major}.{v.minor}.{v.micro}"


def check_java():
    jh = C.setup_java()
    if not jh:
        return BAD, "未找到 JAVA_HOME，也没有项目内置 JDK（.tools/jdk*）"
    exe = Path(jh) / "bin" / "java.exe"
    try:
        out = subprocess.run([str(exe), "-version"], capture_output=True, text=True, timeout=30)
        ver = (out.stderr or out.stdout).splitlines()[0]
        return OK, f"{ver}  (JAVA_HOME={jh})"
    except Exception as e:  # noqa: BLE001
        return BAD, f"JAVA_HOME 指向 {jh} 但无法执行 java: {e}"


def check_pyspark():
    try:
        import pyspark
        major_minor = tuple(int(x) for x in pyspark.__version__.split(".")[:2])
        if major_minor < (3, 4):
            return WARN, f"pyspark {pyspark.__version__} 偏旧，建议 3.5.x"
        return OK, f"pyspark {pyspark.__version__}"
    except ImportError:
        return BAD, "未安装 pyspark，执行：pip install -r requirements.txt"


def check_plot():
    miss = []
    for m in ("pandas", "numpy", "matplotlib"):
        try:
            __import__(m)
        except ImportError:
            miss.append(m)
    if miss:
        return BAD, f"缺少 {', '.join(miss)}，执行：pip install -r requirements.txt"
    import matplotlib
    import numpy
    import pandas
    return OK, f"pandas {pandas.__version__} / numpy {numpy.__version__} / matplotlib {matplotlib.__version__}"


def check_winutils():
    if platform.system() != "Windows":
        return OK, "非 Windows，无需 winutils"
    h = C.setup_hadoop()
    if h:
        return OK, f"winutils 已就绪（HADOOP_HOME={h}）"
    return WARN, "未找到 winutils.exe；只在报 Could not locate executable ... winutils.exe 时才需要补"


def check_data():
    need = ["ratings.csv", "movies.csv"]
    missing = [f for f in need if not C.ml_path(f).exists()]
    if missing:
        return BAD, f"缺少原始数据 {missing}，先跑 python src/00_download.py 或手动解压到 data/raw/{C.ML_DIR}/"
    n = sum(1 for _ in open(C.ml_path("ratings.csv"), encoding="utf-8")) - 1
    return OK, f"data/raw/{C.ML_DIR}/ 就绪，ratings.csv 约 {n:,} 行"


def check_spark_run():
    try:
        spark = C.get_spark("env-check", shuffle=2)
        val = spark.sparkContext.parallelize(range(1, 101)).sum()
        spark.stop()
        if val == 5050:
            return OK, "Spark 实际执行通过（1..100 求和 = 5050）"
        return BAD, f"Spark 计算结果异常：{val}"
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0][:200]
        return BAD, f"Spark 启动失败：{msg}"


def main():
    C.banner("环境自检")
    rows = [
        ("Python", check_python()),
        ("Java / JDK", check_java()),
        ("PySpark", check_pyspark()),
        ("绘图库", check_plot()),
        ("Windows winutils", check_winutils()),
        ("MovieLens 数据", check_data()),
    ]
    for name, (flag, msg) in rows:
        print(f"{flag} {name:<18} {msg}")

    print("\n--- 尝试真正启动一次 Spark ---")
    flag, msg = check_spark_run()
    print(f"{flag} {'Spark 运行':<18} {msg}")

    bad = sum(1 for _, (f, _) in rows if f == BAD) + (1 if flag == BAD else 0)
    print("\n结论：", "全部通过，可以开始跑流程" if bad == 0 else f"有 {bad} 项 FAIL，必须先解决")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
