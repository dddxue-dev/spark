#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
接收方启动器 —— 双击「启动看板.bat」后由它接管。

设计原则：
1. **能跑就不拦**：看板只依赖 Python 标准库，所以只要能执行 Python 就一定能启动。
   pyspark / Java 只有「跑全流程」才需要，这里只警告不阻塞。
2. 所有中文提示都在这个 Python 文件里（不放在 .bat 里），避免 cmd 的 UTF-8 乱码。
3. 端口被占用时自动往后找，不让用户看到 traceback。

用法：
    双击 启动看板.bat              # Windows
    bash 启动看板.sh               # macOS / Linux
    python src/launcher.py --check # 只体检，不启动
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DASH = ROOT / "src" / "06_dashboard.py"

BAR = "=" * 62


def say(msg: str = ""):
    print(msg, flush=True)


def head():
    say(BAR)
    say("   影视平台用户行为分析与影片推荐 · 可视化看板")
    say(BAR)
    say()


def port_free(p: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", p))
            return True
        except OSError:
            return False


def pick_port(start: int = 8770, tries: int = 20) -> int:
    for p in range(start, start + tries):
        if port_free(p):
            return p
    return start


def check_python() -> bool:
    v = sys.version_info
    say(f"[1/4] Python {v.major}.{v.minor}.{v.micro}  ({sys.executable})")
    if v.major == 3 and v.minor >= 13:
        say("      注意：Python 3.13 与 PySpark 3.5 不兼容。")
        say("            只看看板没问题；若要跑全流程，请改用 3.11。")
    elif not (v.major == 3 and 8 <= v.minor <= 12):
        say("      [警告] 推荐 Python 3.8 ~ 3.12，当前版本未经验证。")
    return True


def check_view_deps() -> dict:
    """看板本体只需要标准库；这两个是可选的（影响推荐理由与图表读取）。"""
    got = {}
    for mod in ("pandas", "pyarrow"):
        try:
            __import__(mod)
            got[mod] = True
        except Exception:
            got[mod] = False
    ok = [k for k, v in got.items() if v]
    miss = [k for k, v in got.items() if not v]
    if not miss:
        say("[2/4] 可选依赖齐全（pandas / pyarrow）")
    else:
        say(f"[2/4] 可选依赖缺失：{', '.join(miss)}")
        say("      不影响看板主体功能，仅「推荐理由」与部分读取会降级。")
        say(f"      想补上：{Path(sys.executable).name} -m pip install {' '.join(miss)} "
            "-i https://pypi.tuna.tsinghua.edu.cn/simple")
    return got


def check_java() -> bool:
    """只影响 run_all（跑全流程）。看板不需要 Java。

    复用 common.setup_java() 的探测顺序（项目内置 .tools/jdk* → JAVA_HOME →
    PATH → 常见安装位置），这样「带了 JDK 的完整包」和「自己装过 JDK 的机器」
    都能被认出来。common.py 顶层不导入 pyspark，所以这里导入是安全的。
    """
    try:
        sys.path.insert(0, str(ROOT))
        from src.common import setup_java  # type: ignore
        jh = setup_java()
        if jh:
            say(f"[3/4] Java 已就绪（{jh}）")
            return True
    except Exception:
        pass

    from shutil import which
    if which("java"):
        say("[3/4] Java 已在 PATH 中")
        return True

    say("[3/4] 未找到 Java —— 只影响「跑全流程」，看板不受影响。")
    say("      需要跑全流程时装 JDK 8/11/17：https://adoptium.net/")
    say("      装完若仍报错，把 JDK 目录设成环境变量 JAVA_HOME。")
    return False


def check_output() -> bool:
    ov = ROOT / "output" / "stat" / "overview.csv"
    if ov.exists():
        n = len(list((ROOT / "output" / "figures").glob("*.png")))
        say(f"[4/4] 结果数据就绪（统计表 + {n} 张图表）")
        return True
    say("[4/4] 没找到 output/stat/overview.csv —— 看板会是空的。")
    say("      解决：先跑一遍全流程（见「0-先读我.txt」第 3 步）。")
    return False


def start(port: int, no_browser: bool):
    if not DASH.exists():
        say(f"[错误] 找不到 {DASH}")
        say("       压缩包可能没解压完整，请重新解压。")
        return 2
    cmd = [sys.executable, str(DASH), "--port", str(port)]
    if no_browser:
        cmd.append("--no-browser")
    say()
    say(BAR)
    say(f"   启动中 →  http://127.0.0.1:{port}/")
    say("   浏览器会自动打开；若没反应，手动复制上面网址。")
    say("   ★ 关闭这个黑窗口 = 停止服务。")
    say(BAR)
    say()
    try:
        return subprocess.call(cmd, cwd=str(ROOT))
    except KeyboardInterrupt:
        say("\n已停止。")
        return 0


def main() -> int:
    args = sys.argv[1:]
    no_browser = "--no-browser" in args
    check_only = "--check" in args

    port = 8770
    for i, a in enumerate(args):
        if a == "--port" and i + 1 < len(args):
            try:
                port = int(args[i + 1])
            except ValueError:
                pass

    head()
    check_python()
    check_view_deps()
    check_java()
    has_out = check_output()

    if check_only:
        say()
        say("体检完成。双击「启动看板.bat」即可启动。")
        return 0 if has_out else 1

    port = pick_port(port)
    return start(port, no_browser)


if __name__ == "__main__":
    sys.exit(main())
