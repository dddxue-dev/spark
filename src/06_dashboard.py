#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
06_dashboard.py —— 分析结果可视化看板（本地 Web 界面）

把 output/ 下 Spark 跑出来的 CSV 结果，用一个网页界面呈现，不用再在终端里
cat CSV / 翻文件夹。纯标准库起 HTTP 服务，前端是单文件 HTML（无外部 CDN 依赖）。

用法：
    .tools/py311/tools/python.exe src/06_dashboard.py
    .tools/py311/tools/python.exe src/06_dashboard.py --port 8080 --no-browser

演示建议：先跑 run_all.sh，再开本看板；演示实时流时勾选「自动刷新」，
终端 2 灌数据，看板上的榜单和指标会跟着跳。

接口一览：
    GET /                    看板页面
    GET /api/status          产物就绪状态
    GET /api/overview        总览 + 评分分布 + 用户分层
    GET /api/rank?kind=hot   热门榜 / 口碑榜
    GET /api/genres          类型统计 + 共现矩阵
    GET /api/time            年度 / 星期 / 小时 / 热力图
    GET /api/model           模型对比 + Top-N 双口径 + 网格搜索
    GET /api/stream          实时流三路输出（取最新窗口）
    GET /api/recommend?user=100  单用户推荐（含理由）
"""

from __future__ import annotations

import argparse
import csv
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
STAT = OUT / "stat"
MODEL = OUT / "model"
STREAM = OUT / "stream"
PAGE = Path(__file__).resolve().with_name("dashboard.html")

# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def read_csv(path: Path) -> list[dict]:
    """读 CSV（自动去 BOM），文件不存在返回空列表。"""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    """把 CSV 里的字符串转成数字，转不了原样返回。"""
    if v is None or v == "":
        return None
    try:
        if "." in v or "e" in v.lower():
            return float(v)
        return int(v)
    except (ValueError, AttributeError):
        return v


def coerce(row: dict) -> dict:
    return {k: num(v) for k, v in row.items()}


def read_csv_typed(path: Path) -> list[dict]:
    return [coerce(r) for r in read_csv(path)]


def txt(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


# ---- 中文片名映射（热门片用通用译名，冷门片保留原名） ---- #
REF = ROOT / "data" / "ref"
_zh_cache: dict = {}


def zh_map() -> dict:
    if _zh_cache:
        return _zh_cache
    for r in read_csv(REF / "movies_zh.csv"):
        try:
            _zh_cache[int(r["movie_id"])] = r["title_zh"].strip()
        except (KeyError, ValueError, TypeError):
            pass
    return _zh_cache


def localize(rows: list[dict]) -> list[dict]:
    """把 rows 的 title 换成中文名（有映射时），英文原名放 title_en。"""
    m = zh_map()
    for r in rows:
        try:
            mid = int(r.get("movie_id"))
        except (TypeError, ValueError):
            continue
        z = m.get(mid)
        if z:
            r["title_en"] = r.get("title")
            r["title"] = z
    return rows


# --------------------------------------------------------------------------- #
# 各接口的数据组装
# --------------------------------------------------------------------------- #
def api_status() -> dict:
    checks = [
        ("清洗后数据", ROOT / "data/parquet/ratings"),
        ("统计结果 14 表", STAT / "overview.csv"),
        ("推荐模型", MODEL / "als_model"),
        ("评估指标", MODEL / "metrics.txt"),
        ("14 张图表", OUT / "figures/fig14_recommend_genre.png"),
        ("实时流输出", STREAM / "realtime_top.csv"),
    ]
    items = [{"name": n, "ok": p.exists()} for n, p in checks]
    return {"items": items, "ready": all(i["ok"] for i in items[:5])}


def api_overview() -> dict:
    ov = read_csv_typed(STAT / "overview.csv")
    ov = ov[0] if ov else {}
    dist = read_csv_typed(STAT / "rating_dist.csv")
    levels = read_csv_typed(STAT / "user_level_summary.csv")
    dq = read_csv_typed(STAT / "data_quality.csv")
    return {
        "overview": ov,
        "rating_dist": dist,
        "user_levels": levels,
        "quality": dq[0] if dq else {},
    }


def api_rank(kind: str = "hot") -> dict:
    f = "top_movies_best.csv" if kind == "best" else "top_movies_hot.csv"
    rows = read_csv_typed(STAT / f)
    rows.sort(key=lambda r: (-(r.get("bayes_rating") or r.get("votes") or 0)))
    return {"kind": kind, "rows": localize(rows)}


def api_genres() -> dict:
    stats = read_csv_typed(STAT / "genre_stats.csv")
    stats.sort(key=lambda r: -(r.get("n_ratings") or 0))
    pairs = read_csv_typed(STAT / "genre_cooccur.csv")
    pairs.sort(key=lambda r: -(r.get("lift") or 0))
    return {"stats": stats, "cooccur": pairs[:60]}


def api_time() -> dict:
    return {
        "by_year": read_csv_typed(STAT / "trend_by_year.csv"),
        "by_weekday": read_csv_typed(STAT / "trend_by_weekday.csv"),
        "by_hour": read_csv_typed(STAT / "trend_by_hour.csv"),
        "heatmap": read_csv_typed(STAT / "heatmap_weekday_hour.csv"),
    }


def api_model() -> dict:
    compare = read_csv_typed(MODEL / "model_compare.csv")
    grid = read_csv_typed(MODEL / "grid_search.csv")
    metrics = txt(MODEL / "metrics.txt")
    best = txt(MODEL / "grid_search_best.txt").strip().splitlines()
    return {
        "compare": compare,
        "grid": grid,
        "metrics_text": metrics,
        "best": best[0] if best else "",
    }


def api_stream() -> dict:
    """实时流：同一窗口会多次更新，按窗口去重保留最后一次。"""
    def latest_by(rows, keys, sort_key=None):
        seen = {}
        for r in rows:
            seen[tuple(r.get(k) for k in keys)] = r
        out = list(seen.values())
        if sort_key:
            out.sort(key=sort_key)
        return out

    top = read_csv_typed(STREAM / "realtime_top.csv")
    alerts = read_csv_typed(STREAM / "alerts.csv")
    metrics = read_csv_typed(STREAM / "global_metrics.csv")

    top = latest_by(top, ["窗口起", "movie_id"])
    alerts = latest_by(alerts, ["窗口起", "movie_id"])
    metrics = latest_by(metrics, ["窗口起"])

    last_win = metrics[-1]["窗口起"] if metrics else None
    cur_top = [r for r in top if r["窗口起"] == last_win]
    # 告警是 5 分钟窗口，起止时间与 1 分钟的 metrics 不同，不能共用 last_win
    last_alert_win = alerts[-1]["窗口起"] if alerts else None
    cur_alerts = [r for r in alerts if r["窗口起"] == last_alert_win]
    cur_top.sort(key=lambda r: -(r.get("plays") or 0))
    cur_alerts.sort(key=lambda r: -(r.get("skip_rate") or 0))

    return {
        "window": last_win,
        "top": localize(cur_top[:10]),
        "alerts": localize(cur_alerts[:6]),
        "metrics": metrics[-24:],
        "total_events": metrics[-1].get("events") if metrics else 0,
        "windows": len(metrics),
        "has_data": bool(metrics),
    }


# ---- 标签词云：读 tags.csv 统计词频（首次算完缓存） ---- #
_wc_cache: dict = {}
_wc_lock = threading.Lock()
_WC_STOP = {
    "the","and","of","to","a","in","is","it","that","for","on","with","as","this","was","but",
    "film","movie","movies","films","watch","watched","watching","seen","see","good","great",
    "very","really","best","one","all","his","her","its","has","have","had","not","be","are",
    "you","your","they","them","their","from","about","into","than","then","when","what","who",
    "will","would","can","could","should","more","most","some","any","also","just","like",
    "netflix","dvd","video","vhs","rental","rented","buy","bought","own","owned","collection",
    "based","true","story","classic","comedy","drama","action","sci-fi","war","love","funny",
    "nudity","topless","nude","sex","sexy","erotic","gore","blood","violence",
}


def api_wordcloud() -> dict:
    """标签词云：MovieLens ml-25m tags.csv（109 万条）词频 Top 80。"""
    if _wc_cache:
        return _wc_cache
    with _wc_lock:
        if _wc_cache:
            return _wc_cache
        p = ROOT / "data" / "raw" / "ml-25m" / "tags.csv"
        if not p.exists():
            _wc_cache.update({"words": [], "error": "缺少 data/raw/ml-25m/tags.csv"})
            return _wc_cache
        try:
            import re as _re
            from collections import Counter
            import pandas as pd
            tags = pd.read_csv(p, usecols=["tag"])["tag"].astype(str)
            cnt = Counter()
            for t in tags:
                for w in _re.findall(r"[a-z][a-z\-]{2,}", t.lower()):
                    if w not in _WC_STOP and len(w) <= 18:
                        cnt[w] += 1
            _wc_cache["words"] = [{"text": w, "value": c} for w, c in cnt.most_common(80)]
        except Exception as e:  # noqa: BLE001
            _wc_cache["words"] = []
            _wc_cache["error"] = f"{type(e).__name__}: {e}"
        return _wc_cache


# ---- 推荐：pandas 读 parquet，读不到就降级 ---- #
_rec_cache: dict = {}
_rec_lock = threading.Lock()


def _rec_sig() -> tuple:
    """关键产物指纹：文件增删/更新后自动失效缓存，不必重启看板。"""
    paths = [MODEL / "recommendations.csv", MODEL / "factors.npz",
             ROOT / "data/parquet/movies_genres", ROOT / "data/parquet/ratings"]
    out = []
    for p in paths:
        try:
            out.append(p.stat().st_mtime_ns if p.exists() else 0)
        except OSError:
            out.append(0)
    return tuple(out)


def _load_rec_assets():
    """懒加载：电影类型表 + 每用户偏爱类型 + 推荐结果。"""
    with _rec_lock:
        sig = _rec_sig()
        if _rec_cache and _rec_cache.get("_sig") == sig:
            return _rec_cache
        _rec_cache.clear()
        _rec_cache["_sig"] = sig
        try:
            import pandas as pd
        except ImportError:
            _rec_cache["error"] = "缺少 pandas，推荐接口不可用"
            return _rec_cache

        rec_path = MODEL / "recommendations.csv"
        if not rec_path.exists():
            _rec_cache["error"] = "缺少 recommendations.csv，请先跑 03_recommend_als.py"
            return _rec_cache

        rec = pd.read_csv(rec_path)
        _rec_cache["rec"] = rec

        try:
            mg = pd.read_parquet(ROOT / "data/parquet/movies_genres")
            gmap = (mg.groupby("movie_id")["genre"]
                      .apply(lambda s: "/".join(sorted(set(s))))
                      .to_dict())
            _rec_cache["genres"] = gmap

            rt = pd.read_parquet(ROOT / "data/parquet/ratings")
            liked = rt[rt["rating"] >= 4.0].merge(
                mg, on="movie_id", how="inner"
            )
            pref = (liked.groupby(["user_id", "genre"]).size()
                         .reset_index(name="n")
                         .sort_values(["user_id", "n"], ascending=[True, False]))
            top3 = pref.groupby("user_id").head(3)
            _rec_cache["pref"] = (top3.groupby("user_id")["genre"]
                                       .apply(list).to_dict())
        except Exception as e:  # parquet 读不了就只给分数，不给理由
            _rec_cache["genres"] = {}
            _rec_cache["pref"] = {}
            _rec_cache["warn"] = (
                f"类型信息不可用（{type(e).__name__}: {e}），仅显示预测分。"
                "安装 pyarrow 可恢复推荐理由：pip install pyarrow"
            )

        # ---- 因子矩阵：支持任意用户即时算推荐（不必预先跑过该用户）---- #
        try:
            import numpy as np
            fz = np.load(MODEL / "factors.npz")
            _rec_cache["U"] = fz["user_factors"]
            _rec_cache["I"] = fz["item_factors"]
            _rec_cache["i_ids"] = fz["item_ids"]
            _rec_cache["u_pos"] = {int(u): i for i, u in enumerate(fz["user_ids"])}
            # 用户已评分影片索引（按 user_id 排序，查询用二分定位）
            u_arr = rt["user_id"].to_numpy("int32")
            m_arr = rt["movie_id"].to_numpy("int32")
            order = np.argsort(u_arr, kind="stable")
            _rec_cache["rt_u"] = u_arr[order]
            _rec_cache["rt_m"] = m_arr[order]
            _rec_cache["rt_off"] = np.searchsorted(
                _rec_cache["rt_u"], np.arange(0, 162543, dtype="int32"))
            # 片名 / 年份（用 movies 全表：movies_genres 由 explode 生成，
            # 会漏掉 "(no genres listed)" 的影片，导致推荐片名为空）
            mv_path = ROOT / "data/parquet/movies"
            if mv_path.exists():
                mv = pd.read_parquet(mv_path)[["movie_id", "title", "year"]]
                info = (mv.drop_duplicates("movie_id")
                          .set_index("movie_id").to_dict("index"))
            else:
                info = (mg.drop_duplicates("movie_id")
                          .set_index("movie_id")[["title", "year"]].to_dict("index"))
            _rec_cache["info"] = info
        except Exception as e:  # noqa: BLE001
            _rec_cache["fz_err"] = f"{type(e).__name__}: {e}"

        return _rec_cache


def _recs_from_factors(a: dict, user_id: int, k: int = 10):
    """用因子向量现场算某个用户的 Top-k（点积），并剔除他已评分过的影片。"""
    import numpy as np

    pos = a.get("u_pos", {}).get(int(user_id))
    if pos is None:
        return None
    scores = a["I"] @ a["U"][pos]
    if "rt_off" in a:
        off = a["rt_off"]
        s, e = int(off[user_id]), int(off[user_id + 1]) if user_id + 1 < len(off) else len(a["rt_m"])
        rated = a["rt_m"][s:e]
        if len(rated):
            mask = ~np.isin(a["i_ids"], rated)
            scores = np.where(mask, scores, -1e9)
    top = np.argpartition(-scores, k)[:k]
    top = top[np.argsort(-scores[top])]
    return [(int(a["i_ids"][j]), float(scores[j])) for j in top]


def api_recommend(user_id: int) -> dict:
    a = _load_rec_assets()
    if a.get("error"):
        return {"error": a["error"]}

    rec, gmap, pref = a["rec"], a.get("genres", {}), a.get("pref", {})
    mine = rec[rec["user_id"] == user_id].sort_values("rank_in_list")

    if mine.empty:
        # 不在预计算示例里 → 用因子向量现场算（1~162,541 任意用户都能查）
        live = _recs_from_factors(a, user_id)
        if live:
            info = a.get("info", {})
            prefs = pref.get(user_id, [])
            rows = []
            for i, (mid, sc) in enumerate(live):
                g = str(gmap.get(mid, ""))
                hit = [x for x in g.split("/") if x and x in prefs]
                if hit:
                    reason = "因为你喜欢 " + "、".join(hit)
                elif g:
                    reason = "高分相似影片（" + "/".join(g.split("/")[:2]) + "）"
                else:
                    reason = "高分相似影片"
                meta = info.get(mid, {})
                yr = meta.get("year")
                rows.append({
                    "rank": i + 1,
                    "movie_id": mid,
                    "title": meta.get("title", ""),
                    "year": int(yr) if yr is not None and yr == yr else "",
                    "score": round(sc, 3),
                    "reason": reason,
                })
            off = a.get("rt_off")
            hist = (int(off[user_id + 1] - off[user_id])
                    if off is not None and user_id + 1 < len(off) else None)
            return {
                "user_id": user_id,
                "cold_start": False,
                "prefs": prefs,
                "rows": localize(rows),
                "history": hist,
                "warn": a.get("warn"),
            }

        # 用户不存在（如 999999）：冷启动，退回贝叶斯口碑榜
        best = read_csv_typed(STAT / "top_movies_best.csv")
        best.sort(key=lambda r: -(r.get("bayes_rating") or 0))
        rows = [{
            "rank": i + 1,
            "movie_id": r.get("movie_id"),
            "title": r["title"],
            "year": r.get("year"),
            "score": round(r.get("bayes_rating") or 0, 3),
            "reason": "冷启动兜底：口碑榜（贝叶斯平均）",
        } for i, r in enumerate(best[:10])]
        return {
            "user_id": user_id,
            "cold_start": True,
            "prefs": [],
            "rows": localize(rows),
            "history": 0,
            "warn": a.get("warn"),
        }

    prefs = pref.get(user_id, [])
    rows = []
    for _, r in mine.iterrows():
        g = str(gmap.get(r["movie_id"], ""))
        hit = [x for x in g.split("/") if x and x in prefs]
        if hit:
            reason = "因为你喜欢 " + "、".join(hit)
        elif g:
            reason = "高分相似影片（" + "/".join(g.split("/")[:2]) + "）"
        else:
            reason = "高分相似影片"
        rows.append({
            "rank": int(r["rank_in_list"]),
            "movie_id": int(r["movie_id"]),
            "title": r["title"],
            "year": int(r["year"]) if r["year"] == r["year"] else "",
            "score": round(float(r["pred_score"]), 3),
            "reason": reason,
        })

    return {
        "user_id": user_id,
        "cold_start": False,
        "prefs": prefs,
        "rows": localize(rows),
        "history": None,
        "warn": a.get("warn"),
    }


# --------------------------------------------------------------------------- #
# HTTP 服务
# --------------------------------------------------------------------------- #
ROUTES = {
    "/api/status": api_status,
    "/api/overview": api_overview,
    "/api/genres": api_genres,
    "/api/time": api_time,
    "/api/model": api_model,
    "/api/stream": api_stream,
    "/api/wordcloud": api_wordcloud,
}


class Handler(BaseHTTPRequestHandler):
    server_version = "SparkDashboard/1.0"

    def log_message(self, fmt, *args):  # 静音默认访问日志，只报错误
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self):
        u = urlparse(self.path)
        path, qs = u.path, parse_qs(u.query)

        if path in ("/", "/index.html"):
            if not PAGE.exists():
                self._send(500, b"dashboard.html not found", "text/plain; charset=utf-8")
                return
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            return

        try:
            if path == "/api/rank":
                kind = (qs.get("kind") or ["hot"])[0]
                self._json(api_rank(kind))
            elif path == "/api/recommend":
                raw = (qs.get("user") or ["100"])[0]
                self._json(api_recommend(int(raw)))
            elif path in ROUTES:
                self._json(ROUTES[path]())
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)


def main():
    ap = argparse.ArgumentParser(description="Spark 分析结果可视化看板")
    ap.add_argument("--port", type=int, default=8770, help="端口，默认 8770")
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = ap.parse_args()

    if not PAGE.exists():
        raise SystemExit(f"找不到前端页面：{PAGE}")

    if not (STAT / "overview.csv").exists():
        print("[WARN] output/stat/overview.csv 不存在——先跑 run_all.sh，看板会是空的")

    url = f"http://127.0.0.1:{args.port}/"
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("=" * 62)
    print("  Spark 影视分析看板已启动")
    print(f"  地址：{url}")
    print("  按 Ctrl+C 停止")
    print("=" * 62)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    # 预热：推荐要读 parquet（首次约 5~8 秒）、词云要扫 tags.csv（约 1.6 秒），
    # 放到后台线程里先加载好，演示时第一次点开就是秒回。
    def _warm():
        for fn in (_load_rec_assets, api_wordcloud):
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=_warm, daemon=True).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
