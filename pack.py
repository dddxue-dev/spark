#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
打包成可以直接发给别人的交付包。

默认产出「轻量版」（约 15 MB → 压缩后 8 MB 左右），包含：
    源码 + 数据 + 已跑好的结果 + 手册 + Windows 必需的 winutils + 启动脚本

用法：
    python pack.py                      # 轻量版
    python pack.py --with-python        # 附带便携 Python 3.11（+699 MB，对方零配置）
    python pack.py --with-jdk           # 附带 JRE（+98 MB，对方零配置）
    python pack.py --with-python --with-jdk   # 完全离线版
    python pack.py --no-zip             # 只生成目录，方便先检查内容

产出在 dist/ 下。
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"

# ---------- 复制规则 ----------
COPY_DIRS = ["src", "data", "output", "docs", "sql", "hadoop"]
COPY_FILES = ["requirements.txt", "run_all.sh", "run_all.py", "reset_demo.py", "README.md"]

SKIP_NAMES = {
    "__pycache__", ".git", ".docbuild", ".workbuddy-ai", ".slidep",
    ".venv", ".idea", ".vscode", "Thumbs.db", ".DS_Store",
}
SKIP_SUFFIX = (".pyc", ".pyo", ".crc", ".tmp", ".log")
SKIP_DIR_SUFFIX = ("_ckpt", "checkpoint")


def ignore_fn(d: str, names: list[str]) -> set[str]:
    out = set()
    norm = d.replace("\\", "/")
    # ml-25m 原始数据（678 MB）与清洗后的 Parquet（490 MB）不进包：
    # 交付包保持轻量（结果 + 源码 + 文档），需要重跑全流程时用 00_download.py 自行下载。
    if norm.endswith("data/raw/ml-25m") or norm.endswith("data/parquet"):
        return set(names)
    for n in names:
        p = Path(d) / n
        if n in SKIP_NAMES:
            out.add(n)
        elif n.endswith(SKIP_SUFFIX):
            out.add(n)
        elif p.is_dir() and n.endswith(SKIP_DIR_SUFFIX):
            out.add(n)
    return out


# ---------- 接收方文件（内嵌模板，避免多文件维护） ----------

README_TXT = """\
============================================================
  影视平台用户行为分析与影片推荐 —— 交付包说明
============================================================

这个包里有三种用法，按你的需要挑一条：

  【只想看结果】  双击  docs\\零基础复现与交付手册.html
                  单文件网页，14 张图都内嵌好了，不装任何东西。

  【想看可视化】  双击  启动看板.bat
                  只需要电脑上有 Python（3.8~3.12），不用装 pyspark。

  【想跑一遍】    双击  一键跑全流程.bat
                  需要 Python + Java + pyspark，首次装依赖约 10 分钟。

------------------------------------------------------------
一、包内结构
------------------------------------------------------------
docs\\
  零基础复现与交付手册.html    完整手册网页版（建议先看这个）
  manual.html                  同上，英文文件名的副本（内容完全一样）
  零基础复现与交付手册.docx    同一份手册的 Word 版（可打印）
  architecture.png             系统架构图
  gantt_7d.png                 7 天冲刺甘特图
  milestone_7d.png             里程碑时间轴

src\\                          全部源码（14 个脚本）
  00_check_env.py             环境自检
  00_download.py              下载 MovieLens（数据已附带，通常不需要）
  01_preprocess.py            清洗 + 转 Parquet
  02_batch_stats.py           14 张统计表 + 4 个 SQL
  03_recommend_als.py         ALS 训练与评估
  03_grid_search.py           12 组参数网格搜索
  04_stream_producer.py       实时行为模拟器
  04_stream_job.py            Structured Streaming 作业
  05_visualize.py             14 张图
  06_dashboard.py             看板后端（只依赖标准库）
  dashboard.html              看板前端（无 CDN，离线可用）
  infer.py                    单用户推荐查询
  verify.py                   交付验收（36 项自检）
  launcher.py                 启动器（bat 会调用它）

data\\
  ref\\movies_zh.csv           中文片名对照表（看板显示中文片名用，已含）
  raw\\ml-25m\\               主数据集 2,500 万条（678 MB，未随包附带）
                              需要重跑全流程时：python src/00_download.py --size 25m
  parquet\\                    清洗后的 Parquet（490 MB，未随包附带，跑 01_preprocess.py 生成）

output\\                       已经跑好的结果，可直接看
  figures\\                    14 张图
  stat\\                       14 个统计 CSV
  model\\                      ALS 模型 + 评估指标 + 推荐结果
  stream\\                     实时流输出（热门榜 / 告警 / 指标）

hadoop\\bin\\                   Windows 下 Spark 写文件的必需文件
                              （winutils.exe + hadoop.dll + msvcr100.dll）
                              Mac / Linux 不需要，可以忽略。

------------------------------------------------------------
二、三条路的具体操作
------------------------------------------------------------

【路线 A：只想看结果】（0 分钟，零安装）
  双击 docs\\零基础复现与交付手册.html
  浏览器打开后左侧有目录，点章节跳转。

【路线 B：看可视化看板】（1 分钟）
  1. 确认电脑有 Python（3.8~3.12 都行，推荐 3.11）
     打开命令行输入：python --version
     没有的话装这个版本（★ 安装时勾选 "Add Python to PATH"）：
       https://www.python.org/downloads/release/python-3119/
  2. 双击 启动看板.bat
  3. 浏览器自动打开 http://127.0.0.1:8770/
  4. 用完关掉黑色窗口 = 停止服务

  说明：看板主体只用 Python 标准库，所以只要有 Python 就能看。
        如果提示缺 pandas / pyarrow，不影响主体，只是「推荐理由」会降级。
        Python 3.13 也能看，但跑不了全流程（PySpark 3.5 不兼容）。

【路线 C：从零跑一遍】（约 3 分钟 + 首次装依赖 10 分钟）
  前置：Python 3.11 + JDK 8/11/17
  JDK 下载：https://adoptium.net/（8 或 11 都行，装完重启命令行）

  双击 一键跑全流程.bat
  脚本会自动：检查环境 → 装依赖（清华镜像）→ 依次跑 01→05 → 自动验收

  跑完双击 启动看板.bat 看结果。

------------------------------------------------------------
三、常见问题
------------------------------------------------------------
Q: 双击 bat 一闪就没了？
A: Python 没装或没加进 PATH。先在命令行执行 python --version 确认。

Q: 提示 "Python was not found"，但我明明装过 Python？
A: 你遇到的很可能不是真 Python。Windows 10/11 在
   C:\\Users\\你的用户名\\AppData\\Local\\Microsoft\\WindowsApps\\ 下放了一个
   0 字节的 python.exe 占位程序，运行它会跳到微软商店。
   启动脚本已经会自动跳过它；如果确实装过却找不到，
   重装时务必勾选 "Add Python to PATH"，装完关掉命令行窗口再开。

Q: 提示 "Python 3.13 与 PySpark 不兼容"？
A: 只看看板可以忽略；要跑全流程请换成 3.11。

Q: 提示找不到 Java？
A: 只看看板不影响。要跑全流程装 JDK，装完若还报错，把 JDK 目录
   设成环境变量 JAVA_HOME。

Q: 看板打开是空白 / 没有数据？
A: output\\stat\\overview.csv 不存在。先跑一次 一键跑全流程.bat。

Q: 端口 8770 被占用？
A: 启动器会自动往后找空闲端口，看窗口里打印的实际网址。

Q: Mac / Linux 怎么用？
A: bash 启动看板.sh        （看板）
   python3 run_all.py      （跑全流程，Mac/Linux 不需要 hadoop 目录）

Q: 想把这个看板发给第三个人看？
A: 让他也解压一份，双击 启动看板.bat。看板是本地服务，
   127.0.0.1 只有自己电脑能访问。

------------------------------------------------------------
四、这个项目做了什么（一句话版）
------------------------------------------------------------
用 Spark 处理 MovieLens 25M 的 2,500 万条评分，做四件事：
  1. 批处理统计：14 张表（热门榜、口碑榜、类型、时间分布）
  2. 推荐模型：ALS 矩阵分解，RMSE 0.8264，比最优基线（物品均值 0.9641）好 14.3%
  3. 实时流：Structured Streaming 做热门榜 + 跳出率告警
  4. 可视化：14 张静态图 + 7 个面板的交互看板

详细说明看 docs\\零基础复现与交付手册.html。
"""

# 注意：.bat 里绝对不要写中文。
# Windows 的 cmd 在 chcp 65001 生效前就按系统代码页（GBK）解析批处理内容，
# 中文会被拆成非法命令（报 "'奖瑙嗘帹鑽愮湅鏉?' 不是内部或外部命令"）。
# 所以 bat 只做「找 Python → 转交 Python 脚本」，所有中文提示由 Python 输出。

# 找 Python 的公共片段。三处坑都要躲：
#   1. .tools/py311        包内自带（打包时加了 --with-python 才有）
#   2. py -3               微软 Python Launcher，不受 Store 存根影响，最可靠
#   3. where python        要排除 %LOCALAPPDATA%\WindowsApps\python.exe 这个
#                          0 字节 Store 存根，否则执行会弹应用商店
PYFIND = r"""set "PY="
if exist ".tools\py311\tools\python.exe" (
  set "PY=".tools\py311\tools\python.exe""
  goto :havepy
)
where py >nul 2>nul
if errorlevel 1 goto :try_path
py -3 -c "import sys" >nul 2>nul
if errorlevel 1 goto :try_path
set "PY=py -3"
goto :havepy
:try_path
for /f "delims=" %%p in ('where python 2^>nul') do (
  echo %%p | findstr /i "WindowsApps" >nul 2>nul
  if errorlevel 1 if not defined PY set "PY="%%p""
)
if not defined PY goto :nopython
:havepy"""

NOPYTHON_HINT = r""":nopython
echo.
echo  [!] Python not found.
echo.
echo      Note: a python.exe under WindowsApps is only a Microsoft Store
echo      placeholder, NOT a real interpreter. Install Python properly:
echo.
echo      1. Download Python 3.11:
echo         https://www.python.org/downloads/release/python-3119/
echo      2. During install, CHECK "Add Python to PATH"
echo      3. Close this window, then double-click again.
echo.
echo      Only want to read the results? Open in a browser:
echo      docs\manual.html
echo.
pause
exit /b 1"""

LAUNCH_BAT = r"""@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
title Movie Dashboard

{PYFIND}

%PY% src\launcher.py %*
goto :done

{NOPY}

:done
if errorlevel 1 pause
"""

LAUNCH_SH = r"""#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
PY=python3
[ -x ".tools/py311/tools/python.exe" ] && PY=".tools/py311/tools/python.exe"
exec "$PY" src/launcher.py "$@"
"""

RUN_BAT = r"""@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
title Run All

{PYFIND}

echo Python: %PY%
%PY% -c "import pyspark" >nul 2>nul
if errorlevel 1 (
  echo.
  echo [1/2] First run: installing dependencies via Tsinghua mirror...
  echo       Takes about 5-10 minutes. Please wait.
  %PY% -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  if errorlevel 1 (
    echo.
    echo [!] Install failed. Run this manually:
    echo     %PY% -m pip install pyspark==3.5.1 pandas numpy matplotlib pyarrow -i https://pypi.tuna.tsinghua.edu.cn/simple
    pause
    exit /b 1
  )
) else (
  echo [1/2] Dependencies OK
)

echo [2/2] Running pipeline...
echo.
%PY% run_all.py %*
echo.
pause
goto :eof

{NOPY}
"""

RUN_SH = r"""#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
PY=python3
[ -x ".tools/py311/tools/python.exe" ] && PY=".tools/py311/tools/python.exe"
exec "$PY" run_all.py "$@"
"""


def _render(tpl: str) -> str:
    return tpl.replace("{PYFIND}", PYFIND).replace("{NOPY}", NOPYTHON_HINT)


GENERATED = {
    "0-先读我.txt": README_TXT,
    "启动看板.bat": _render(LAUNCH_BAT),
    "启动看板.sh": LAUNCH_SH,
    "一键跑全流程.bat": _render(RUN_BAT),
    "一键跑全流程.sh": RUN_SH,
}


# ---------- 打包 ----------

def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        print(f"  [跳过] {src.name} 不存在")
        return
    if src.is_file():
        shutil.copy2(src, dst)
        return
    shutil.copytree(src, dst, ignore=ignore_fn)


def dir_size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def find_jdk() -> Path | None:
    """找本机可用的 JDK/JRE 目录，供 --with-jdk 使用。"""
    cands = [
        Path("D:/huanjing/java8/java8"),
        Path("C:/Program Files/Eclipse Adoptium"),
        Path("C:/Program Files/Java"),
        Path("C:/Program Files/Amazon Corretto"),
        Path("C:/Program Files/Microsoft"),
        Path("/usr/lib/jvm"),
    ]
    for c in cands:
        if (c / "bin" / "java.exe").exists() or (c / "bin" / "java").exists():
            return c
        if c.is_dir():
            for sub in sorted(c.iterdir(), reverse=True):
                if (sub / "bin" / "java.exe").exists() or (sub / "bin" / "java").exists():
                    return sub
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-python", action="store_true", help="附带便携 Python（+699MB）")
    ap.add_argument("--with-jdk", action="store_true", help="附带 JRE（+98MB）")
    ap.add_argument("--jdk-path", default="", help="手动指定 JDK 目录（配合 --with-jdk）")
    ap.add_argument("--no-zip", action="store_true", help="只生成目录，不压缩")
    ap.add_argument("--name", default="大数据-影视推荐-交付包")
    args = ap.parse_args()

    pkg = DIST / args.name
    if pkg.exists():
        # 不用 shutil.rmtree —— 环境安全策略会拦截批量删除。
        # 改名归档即可，dist/ 是本次构建的临时产物，用户可自行清理。
        bak = DIST / f"{args.name}_old_{time.strftime('%H%M%S')}"
        pkg.rename(bak)
        print(f"已有同名目录，归档为 {bak.name}")
    pkg.mkdir(parents=True)

    t0 = time.time()
    print(f"打包目标：{pkg}\n")

    print("[1/4] 复制目录")
    for d in COPY_DIRS:
        copy_tree(ROOT / d, pkg / d)
        print(f"      {d:10s} {dir_size(pkg / d) / 1024 / 1024:8.2f} MB")

    print("\n[2/4] 复制根文件")
    for f in COPY_FILES:
        src = ROOT / f
        if src.exists():
            shutil.copy2(src, pkg / f)
            print(f"      {f}")

    print("\n[3/4] 生成接收方文件")
    for name, content in GENERATED.items():
        # .bat 必须是 CRLF —— cmd 对 LF-only 的批处理解析异常，
        # 会把相邻行合并、并插入大量空行。.sh 必须保持 LF。
        nl = "\r\n" if name.lower().endswith(".bat") else "\n"
        (pkg / name).write_text(content, encoding="utf-8", newline=nl)
        print(f"      {name}")

    # 手册的英文别名：bat 里不能写中文路径，非中文系统也好找
    src_html = ROOT / "docs" / "零基础复现与交付手册.html"
    if src_html.exists():
        shutil.copy2(src_html, pkg / "docs" / "manual.html")
        print("      docs/manual.html（手册英文别名，bat 指向它）")

    if args.with_python:
        print("\n[4/4] 附带便携 Python")
        src = ROOT / ".tools" / "py311"
        if src.exists():
            shutil.copytree(src, pkg / ".tools" / "py311", ignore=ignore_fn)
            print(f"      .tools/py311  {dir_size(pkg / '.tools') / 1024 / 1024:.0f} MB")
        else:
            print("      [跳过] .tools/py311 不存在")
    else:
        print("\n[4/4] 不附带 Python（对方需自装 3.11）")

    if args.with_jdk:
        jdk = Path(args.jdk_path) if args.jdk_path else find_jdk()
        if jdk and ((jdk / "bin" / "java.exe").exists() or (jdk / "bin" / "java").exists()):
            # 放到 .tools/jdk8，common.setup_java() 会扫 .tools/jdk*
            shutil.copytree(jdk, pkg / ".tools" / "jdk8", ignore=ignore_fn)
            print(f"      .tools/jdk8  {dir_size(pkg / '.tools' / 'jdk8') / 1024 / 1024:.0f} MB")
        else:
            print("      [跳过] 未找到可用的 JDK 目录（可用 --jdk-path 指定）")

    total = dir_size(pkg)
    n_files = sum(1 for _ in pkg.rglob("*") if _.is_file())
    print(f"\n目录体积：{total / 1024 / 1024:.1f} MB，{n_files} 个文件")

    if not args.no_zip:
        zpath = DIST / f"{args.name}.zip"
        if zpath.exists():
            zpath.unlink()
        print(f"\n压缩中 → {zpath.name}")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in sorted(pkg.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(pkg.parent))
        zsize = zpath.stat().st_size / 1024 / 1024
        print(f"压缩包：{zsize:.1f} MB")
        if zsize > 100:
            print("  提示：超过 100 MB，微信/邮件可能传不了。用网盘或去掉 --with-python/--with-jdk。")

    print(f"\n完成，耗时 {time.time() - t0:.1f}s")
    print("=" * 62)
    print("发给别人时，让他按这个顺序：")
    print("  1. 解压")
    print("  2. 先读 0-先读我.txt")
    print("  3. 只想看结果 → 双击 docs\\零基础复现与交付手册.html")
    print("  4. 想看看板   → 双击 启动看板.bat")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
