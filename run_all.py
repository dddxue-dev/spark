#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
一键运行（跨平台版）—— 下载 → 预处理 → 统计 → 模型 → 图表

和 run_all.sh 功能等价，但 Windows 上不需要 Git Bash：
    双击「一键跑全流程.bat」会调用本文件。

命令行用法：
    python run_all.py                 # 全流程（跳过下载，数据已随包附带）
    python run_all.py 1 2 3           # 只跑指定步骤
    python run_all.py --with-download # 强制重新下载数据

步骤编号：
    0   下载 MovieLens（数据已附带时不需要）
    env 环境自检
    1   数据预处理
    2   离线多维统计（14 表 + 4 个 SQL）
    3   ALS 推荐模型
    3b  超参网格搜索
    4   实时流（需另开终端跑 04_stream_producer.py）
    5   生成 14 张图
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

# 中文输出在 Windows 下必须显式声明编码，否则 print 会 UnicodeEncodeError
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

STEPS = {
    "0":  ("步骤 0   下载 MovieLens",        "00_download.py",       []),
    "env": ("环境自检",                       "00_check_env.py",      []),
    "1":  ("步骤 1   数据预处理",             "01_preprocess.py",     []),
    "2":  ("步骤 2   离线多维统计",           "02_batch_stats.py",    []),
    "3":  ("步骤 3   ALS 推荐模型",           "03_recommend_als.py",  []),
    "3b": ("步骤 3b  超参网格搜索",           "03_grid_search.py",    []),
    "4":  ("步骤 4   实时流（120 秒）",       "04_stream_job.py",     ["--query-seconds", "120"]),
    "5":  ("步骤 5   生成图表",               "05_visualize.py",      []),
}
DEFAULT = ["0", "1", "2", "3", "3b", "5"]

LINE = "############################################################"


def pick_python() -> str:
    """优先项目内置便携 Python，其次虚拟环境，最后当前解释器。"""
    for rel in (".tools/py311/tools/python.exe", ".venv/Scripts/python.exe", ".venv/bin/python"):
        p = ROOT / rel
        if p.exists():
            return str(p)
    return sys.executable


def run_one(py: str, key: str) -> bool:
    name, script, extra = STEPS[key]
    path = SRC / script
    if not path.exists():
        print(f"\n[跳过] {name} —— 找不到 {path}")
        return False
    print(f"\n{LINE}\n#  {name}\n{LINE}", flush=True)
    t0 = time.time()
    try:
        code = subprocess.call([py, str(path)] + extra, cwd=str(ROOT))
    except KeyboardInterrupt:
        print("\n已中断。")
        raise
    dt = time.time() - t0
    if code == 0:
        print(f"--> {name} 完成，耗时 {dt:.0f}s", flush=True)
        return True
    print(f"--> [失败] {name} 退出码 {code}，耗时 {dt:.0f}s", flush=True)
    return False


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}

    if "--help" in flags or "-h" in flags:
        print(__doc__)
        return 0

    py = pick_python()
    print(f"Python: {py}")
    try:
        v = subprocess.check_output([py, "-V"], text=True).strip()
        print(f"版本:   {v}")
    except Exception:
        pass

    if "--with-download" in flags:
        skip_download = False
    else:
        # 主数据 ml-25m（678 MB）已在本机时跳过下载；没有则自动下载
        skip_download = (ROOT / "data" / "raw" / "ml-25m" / "ratings.csv").exists()

    keys = args if args else list(DEFAULT)
    bad = [k for k in keys if k not in STEPS]
    if bad:
        print(f"[错误] 未知步骤：{bad}")
        print(f"       可用：{list(STEPS)}")
        return 2

    t0 = time.time()
    failed = []

    for k in keys:
        if k == "0" and skip_download:
            print("\n[跳过] 步骤 0 —— 数据已存在（想重新下载用 --with-download）")
            run_one(py, "env")   # 仍然做一次环境自检
            continue
        ok = run_one(py, k)
        if not ok and k not in ("env",):
            failed.append(k)

    dt = time.time() - t0
    print("\n" + "=" * 60)
    if failed:
        print(f"  有 {len(failed)} 个步骤失败：{failed}")
        print("  往上翻，看第一个失败处的报错。")
        print("=" * 60)
        return 1
    print(f"  全部完成，总耗时 {dt:.0f}s")
    print("  统计：output/stat/   模型：output/model/   图表：output/figures/")
    print(f"  单用户推荐：{py} src/infer.py --user 1 --explain")
    print(f"  验收自检：  {py} src/verify.py")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
