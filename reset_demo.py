"""演示前清场：把已有产物归档到 backup_pre_demo/<时间戳>/，看板回到“空白起步”状态。

归档范围（不影响原始输入 data/raw 与中文片名 data/ref）：
  data/parquet            清洗入库结果
  data/synthetic/stream   实时流输入事件
  output/stat             离线统计 14 表
  output/model            模型 / 指标 / 推荐 / factors.npz
  output/stream           实时流输出与 checkpoint
  output/figures          14 张图表
  output/demo             模拟影评与票房

用法：
  python reset_demo.py            # 归档并清空（演示从 0 开始前执行）
  python reset_demo.py --restore  # 恢复最近一次归档（演示前想先看看完整效果）
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKUP_ROOT = ROOT / "backup_pre_demo"

TARGETS = [
    "data/parquet",
    "data/synthetic/stream",
    "output/stat",
    "output/model",
    "output/stream",
    "output/figures",
    "output/demo",
]


def _move(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    shutil.move(str(src), str(dst))
    return True


def do_reset() -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    bak = BACKUP_ROOT / ts
    moved = []
    for rel in TARGETS:
        src = ROOT / rel
        if _move(src, bak / rel):
            moved.append(rel)
    print(f"已归档 {len(moved)} 项到 {bak.relative_to(ROOT)}：")
    for rel in moved:
        print(f"  - {rel}")
    if not moved:
        print("（当前已经是空白状态，无需清理）")
    print("\n看板现在是空白起步：按步骤运行后刷新即可看到数据逐块出现。")
    print(f"想恢复：python reset_demo.py --restore   （会恢复最近一次归档 {ts}）")


def do_restore() -> None:
    if not BACKUP_ROOT.exists():
        raise SystemExit("没有找到 backup_pre_demo/，无法恢复")
    backups = sorted(p for p in BACKUP_ROOT.iterdir() if p.is_dir())
    if not backups:
        raise SystemExit("backup_pre_demo/ 为空，无法恢复")
    bak = backups[-1]
    restored = []
    for rel in TARGETS:
        src = bak / rel
        if src.exists():
            dst = ROOT / rel
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            restored.append(rel)
    try:
        bak.rmdir()
    except OSError:
        pass
    print(f"已从 {bak.name} 恢复 {len(restored)} 项：")
    for rel in restored:
        print(f"  - {rel}")
    print("\n看板刷新后应恢复为完整数据。")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--restore", action="store_true", help="恢复最近一次归档")
    args = ap.parse_args()
    if args.restore:
        do_restore()
    else:
        do_reset()


if __name__ == "__main__":
    main()
