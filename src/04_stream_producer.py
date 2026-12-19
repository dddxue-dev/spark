"""步骤 4a：模拟实时行为日志生成器（只用标准库，不需要 Spark）。

每 interval 秒向监听目录写一个 JSON 文件，每个文件约 rate 条事件。

生成逻辑尽量贴近真实平台：
  1) 影片热度长尾：从热门片池里按 Zipf 分布抽片，少数片占大部分流量；
  2) 会话式行为：一次访问先产生 view(曝光)，随后要么 play(播放) 要么 skip(跳出)；
  3) 少数"问题片"跳出率被刻意调高，用来触发告警。

事件类型：view(曝光) / play(播放) / like(收藏) / rate(评分) / skip(跳出)

用法：
  python src/04_stream_producer.py --batches 30 --rate 150 --interval 1
  python src/04_stream_producer.py            # 无限生成，Ctrl+C 停止
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

DEVICES = ["android", "ios", "web", "tv"]
POOL_SIZE = 60


def load_pool():
    """取一个 60 部的热门片池，并给每部片设定固定的跳出倾向。"""
    path = C.ml_path("movies.csv")
    if not path.exists():
        raise SystemExit(f"缺少 {path}，先跑 python src/00_download.py")

    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append((int(row["movieId"]), row["title"]))

    rng = random.Random(2026)                 # 固定种子，保证每次片池一致
    pool = rng.sample(rows, min(POOL_SIZE, len(rows)))
    out = []
    for i, (mid, title) in enumerate(pool):
        # 前 3 部是"问题片"（跳出率很高），其余按 id 决定
        skip_p = 0.62 if i < 3 else (0.30 if i < 10 else 0.10)
        out.append({"movie_id": mid, "title": title, "skip_p": skip_p})
    return out


def zipf_pick(pool, rng):
    """按 1/(rank+1)^0.8 加权抽片，制造长尾热度。"""
    weights = [1.0 / ((i + 1) ** 0.8) for i in range(len(pool))]
    return rng.choices(pool, weights=weights, k=1)[0]


def make_session(users, pool, rng):
    """一次访问 = 1 个 view + (play 或 skip)，偶尔追加 like/rate。"""
    mv = zipf_pick(pool, rng)
    uid = rng.choice(users)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    dur = rng.randint(1800, 9000)

    def ev(kind, **kw):
        e = {
            "event_id": uuid.uuid4().hex[:12],
            "user_id": uid,
            "movie_id": mv["movie_id"],
            "event": kind,
            "position_sec": rng.randint(0, dur),
            "duration_sec": dur,
            "device": rng.choice(DEVICES),
            "ts": ts,
        }
        e.update(kw)
        return e

    events = [ev("view")]
    if rng.random() < mv["skip_p"]:
        events.append(ev("skip", position_sec=rng.randint(0, 120)))
    else:
        events.append(ev("play"))
        r = rng.random()
        if r < 0.06:
            events.append(ev("like"))
        elif r < 0.10:
            events.append(ev("rate", rating=rng.choice([1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0])))
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.STREAM_IN))
    ap.add_argument("--batches", type=int, default=0, help="生成批数，0 = 无限")
    ap.add_argument("--rate", type=int, default=150, help="每批约多少条事件")
    ap.add_argument("--interval", type=float, default=1.0, help="批间隔秒数")
    ap.add_argument("--users", type=int, default=200, help="模拟用户池大小")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed) if args.seed is not None else random.Random()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    users = list(range(1, args.users + 1))
    pool = load_pool()

    print(f"监听目录：{out}")
    print(f"影片池 {len(pool)} 部（前 3 部为高跳出问题片）/ 用户池 {len(users)} 人")
    print(f"每批约 {args.rate} 条事件 / 间隔 {args.interval}s\n")

    i = 0
    try:
        while True:
            i += 1
            fname = out / f"events_{int(time.time() * 1000)}_{i:05d}.json"
            tmp = fname.with_suffix(".tmp")
            n = 0
            with open(tmp, "w", encoding="utf-8") as f:
                while n < args.rate:
                    for e in make_session(users, pool, rng):
                        f.write(json.dumps(e, ensure_ascii=False) + "\n")
                        n += 1
            tmp.replace(fname)        # 原子改名，避免流作业读到半个文件
            print(f"[{datetime.now():%H:%M:%S}] 第 {i} 批 → {fname.name}  ({n} 条)")
            if args.batches and i >= args.batches:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n已停止")
    print(f"共生成 {i} 批")


if __name__ == "__main__":
    main()
