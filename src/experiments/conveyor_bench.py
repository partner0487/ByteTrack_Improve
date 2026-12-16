"""輸送帶壓力測試：抽幀（加速）、遮擋帶、偵測擾動 × 追蹤器設定 → 指標與計數誤差。

標準答案永遠由全幀率 gt.txt 推導（抽幀只是取子集），不重新關聯。

用法：python -m src.experiments.conveyor_bench --seq data/conveyor/peppercorns_03 --out results/peppercorns_03
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.metrics import evaluate
from src.tracker import BYTETracker, TrackerConfig

NATIVE_FPS = 192.9


# ---------------------------------------------------------------- 讀寫
def load_mot(path, kind):
    arr = np.loadtxt(path, delimiter=",", ndmin=2)
    out = {}
    for r in arr:
        f = int(r[0])
        x1, y1, w, h = r[2:6]
        if kind == "gt":
            out.setdefault(f, []).append((int(r[1]), x1, y1, x1 + w, y1 + h))
        else:
            out.setdefault(f, []).append((x1, y1, x1 + w, y1 + h, float(r[6])))
    return out


# ---------------------------------------------------------------- 壓力測試
def subsample(gt, dets, num_frames, k):
    keep = list(range(1, num_frames + 1, k))
    remap = {f: i + 1 for i, f in enumerate(keep)}
    return ({remap[f]: gt.get(f, []) for f in keep},
            {remap[f]: dets.get(f, []) for f in keep}, len(keep))


def occlude(gt, dets, band):
    """水平遮擋帶 (y0, y1)：框被遮住的部分裁掉，信心乘上可見比例；可見比例 < 0.25 的框消失。
    標準答案同樣只保留可見比例 >= 0.25 的部分（看不到的不算漏追）。"""
    if band is None:
        return gt, dets
    y0, y1 = band

    def visible(x1, y1_, x2, y2):
        h = y2 - y1_
        hidden = max(0.0, min(y2, y1) - max(y1_, y0))
        vis = 1 - hidden / max(h, 1e-6)
        # 可見部分的框（取較大的那一截）
        top = (y1_, min(y2, y0)) if y1_ < y0 else None
        bot = (max(y1_, y1), y2) if y2 > y1 else None
        parts = [p for p in (top, bot) if p and p[1] > p[0]]
        if not parts:
            return 0.0, None
        a, b = max(parts, key=lambda p: p[1] - p[0])
        return vis, (x1, a, x2, b)

    g2, d2 = {}, {}
    for f, rows in gt.items():
        for tid, *b in rows:
            vis, vb = visible(*b)
            if vis >= 0.25:
                g2.setdefault(f, []).append((tid, *vb))
    for f, rows in dets.items():
        for *b, s in rows:
            vis, vb = visible(*b)
            if vis >= 0.25:
                d2.setdefault(f, []).append((*vb, s * vis))
    return g2, d2


def perturb(dets, drop, score_jitter, rng):
    if drop == 0 and score_jitter == 0:
        return dets
    out = {}
    for f, rows in dets.items():
        for *b, s in rows:
            if rng.random() < drop:
                continue
            s2 = float(np.clip(s - abs(rng.normal(0, score_jitter)), 0.0, 1.0))
            out.setdefault(f, []).append((*b, s2))
    return out


# ---------------------------------------------------------------- 計數
def crossings(tracks_by_frame, line_y):
    """tracks_by_frame: {f: [(id, x1,y1,x2,y2)]}。回傳穿越 line_y（往下）的 id 集合。"""
    last, crossed = {}, set()
    for f in sorted(tracks_by_frame):
        for tid, x1, y1, x2, y2 in tracks_by_frame[f]:
            cy = (y1 + y2) / 2
            if tid in last and last[tid] < line_y <= cy:
                crossed.add(tid)
            last[tid] = cy
    return crossed


def count_tracks(tracks, line_y, predictive=True, exit_y=None):
    """依軌跡完整位置歷史（含確認前的第一個位置）計算往下穿越 line_y 的軌跡數。

    predictive=False：傳統越線，前後兩個觀測位置跨過計數線才算。
    predictive=True ：另外把最後一個位置加上 Kalman 速度外推一步，若會離開畫面（>= exit_y）也算。
                      低幀率時工件可能在計數線前最後被看到一次、下一次取樣已離開畫面，傳統越線會漏數。
                      外推後仍在畫面內就結束的軌跡（偵測漏失、ID 換號）不外推，避免重複計數。"""
    n = 0
    for t in tracks:
        ys = [h[2] for h in t.history]
        hit = any(a < line_y <= b for a, b in zip(ys[:-1], ys[1:]))
        if not hit and predictive and t.mean is not None and ys[-1] < line_y:
            hit = ys[-1] + t.mean[5] >= max(line_y, exit_y if exit_y is not None else line_y)
        n += hit
    return n


def run_tracker(cfg, dets, num_frames):
    trk = BYTETracker(cfg)
    pred = {}
    for f in range(1, num_frames + 1):
        rows = dets.get(f, [])
        out = trk.update(np.array(rows, dtype=float).reshape(-1, 5))
        pred[f] = [(t.track_id, *t.tlbr) for t in out]
    return pred, trk.all_confirmed()


TRACKERS = {
    "high_only": dict(high_only=True),                                   # 官方，只用高信心框
    "bytetrack": dict(),                                                 # 官方 ByteTrack
    "+belt": dict(belt_prior=True),                                      # ＋輸送帶速度先驗
    "+belt+center": dict(belt_prior=True, assoc="center", shape_from_det=True),               # ＋中心距離匹配（完整改良版）
    "+belt+center/high_only": dict(belt_prior=True, assoc="center", shape_from_det=True, high_only=True),  # 改良版但只用高信心框
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skips", default="1,2,3,4,6,8")
    ap.add_argument("--bands", default="0,40,80,120,160", help="遮擋帶高度（px，置中於畫面）")
    ap.add_argument("--drops", default="0,0.1,0.2,0.3")
    ap.add_argument("--jitter", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dets", default="dets.txt", help="偵測快取檔名（dets.txt＝門檻切割，dets_yolo.txt＝YOLO）")
    ap.add_argument("--start", type=int, default=1, help="從第幾幀開始評估（YOLO 只評估沒參與訓練的後半段）")
    args = ap.parse_args()

    seq = Path(args.seq)
    gt_full = load_mot(seq / "gt.txt", "gt")
    det_full = load_mot(seq / args.dets, "det")
    n_full = len((seq / "frame_index.txt").read_text(encoding="utf-8").splitlines())
    if args.start > 1:
        s0 = args.start - 1
        gt_full = {f - s0: v for f, v in gt_full.items() if f > s0}
        det_full = {f - s0: v for f, v in det_full.items() if f > s0}
        n_full -= s0
    H = 864
    line_y = H * 0.75

    # 實際通過的工件數：由全幀率、無遮擋的標準答案計算，所有條件共用（不隨抽幀改變）
    gt_count = len(crossings(gt_full, line_y))

    rows = []
    grid = itertools.product([int(s) for s in args.skips.split(",")],
                             [int(b) for b in args.bands.split(",")],
                             [float(d) for d in args.drops.split(",")])
    for k, band_h, drop in grid:
        gt, dets, n = subsample(gt_full, det_full, n_full, k)
        band = None if band_h == 0 else (H / 2 - band_h / 2, H / 2 + band_h / 2)
        gt, dets = occlude(gt, dets, band)
        dets = perturb(dets, drop, args.jitter if drop > 0 else 0, np.random.default_rng(args.seed))
        fps = NATIVE_FPS / k
        for name, opts in TRACKERS.items():
            cfg = TrackerConfig(frame_rate=fps, **opts)
            pred, tracks = run_tracker(cfg, dets, n)
            m = evaluate(gt, pred, n)
            c = count_tracks(tracks, line_y, predictive=True, exit_y=H * 0.95)
            c_line = count_tracks(tracks, line_y, predictive=False)
            m.update(seq=seq.name, skip=k, speed_x=k, band=band_h, drop=drop, tracker=name,
                     count_gt=gt_count, count_pred=c, count_line=c_line,
                     count_err_pct=100 * abs(c - gt_count) / max(gt_count, 1),
                     count_line_err_pct=100 * abs(c_line - gt_count) / max(gt_count, 1))
            rows.append(m)
            print(f"skip={k} band={band_h} drop={drop} {name:24s} HOTA={m['HOTA']:5.1f} IDF1={m['IDF1']:5.1f} "
                  f"IDSW={m['IDSW']:4d} count {c}/{gt_count} (line {c_line})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "bench.csv", index=False, encoding="utf-8-sig")
    (out / "args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
