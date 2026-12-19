"""步骤 0b：下载 MovieLens 数据（默认 ml-25m，约 678 MB；small 为旧版对照数据）。

用法：python src/00_download.py [--size 25m|small|1m]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

URLS = {
    "small": ("ml-latest-small", "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"),
    "1m": ("ml-1m", "https://files.grouplens.org/datasets/movielens/ml-1m.zip"),
    "25m": ("ml-25m", "https://files.grouplens.org/datasets/movielens/ml-25m.zip"),
}


def _download(url: str, dest: Path) -> None:
    """先按正常证书校验下载；失败则退回不校验并提示（校园网/代理常拦截证书）。"""
    try:
        ctx = ssl.create_default_context()
        try:
            import certifi
            ctx.load_verify_locations(certifi.where())
        except ImportError:
            pass
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r, \
                open(dest, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)   # 分块写，678MB 不能整块读进内存
        return
    except Exception as e:  # noqa: BLE001
        print(f"  正常下载失败（{type(e).__name__}），改用不校验证书方式重试…")

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(url, context=ctx, timeout=120) as r, \
            open(dest, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="25m", choices=list(URLS))
    args = ap.parse_args()

    name, url = URLS[args.size]
    C.ensure_dirs()
    target = C.DATA_RAW / name
    if (target / "ratings.csv").exists():
        print(f"已存在，跳过下载：{target}")
        return

    zip_path = C.DATA_RAW / f"{name}.zip"
    print(f"下载 {url}")
    _download(url, zip_path)
    md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    print(f"MD5 = {md5}")

    with zipfile.ZipFile(zip_path) as z:
        z.extractall(C.DATA_RAW)
    zip_path.unlink()

    # 记录下载校验信息，供报告"数据集说明"引用
    (C.DATA_RAW / "DOWNLOAD_LOG.txt").open("a", encoding="utf-8").write(
        f"{name}\t{url}\tmd5={md5}\n"
    )
    print(f"解压完成：{target}")


if __name__ == "__main__":
    main()
