"""由 Tablesort 錄影半自動產生 MOT 格式的標準答案。

1. 偵測：多幀中位數當背景，工件比背景暗 → 門檻切割＋連通元件 → 框
2. 關聯：192.9 fps 下相鄰幀，以全域輸送帶位移（相鄰幀所有配對位移的中位數）
   平移上一幀的框，與這一幀做匈牙利匹配；閘門內若有第二個候選就記為「有歧義」
3. 輸出 gt.txt、dets.txt（MOT 格式）、frame_index.txt、統計

用法：python -m src.conveyor.build_gt --frames data/.../peppercorns_03 --out data/conveyor/peppercorns_03
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .frames import BELT_X, list_frames, load_frame


def background(paths, n=60):
    idx = np.linspace(0, len(paths) - 1, min(n, len(paths))).astype(int)
    stack = np.stack([cv2.cvtColor(load_frame(paths[i]), cv2.COLOR_BGR2GRAY) for i in idx])
    return np.median(stack, axis=0).astype(np.float32)


def segment(gray, bg, diff_thr=80):
    """門檻切割（排除工件周圍的陰影）。回傳 (連通元件標籤, 元件數, 面積, 亮度差圖)。"""
    diff = bg - gray.astype(np.float32)
    mask = (diff > diff_thr).astype(np.uint8)
    mask[:, :BELT_X[0]] = 0
    mask[:, BELT_X[1]:] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    return lab, n, stats[:, 4], diff


def single_area(paths, bg, diff_thr=80, min_area=250, n=80):
    """單顆工件面積：抽樣各幀、不碰畫面上下緣的元件面積中位數（多數元件是單顆）。"""
    areas = []
    for i in np.linspace(0, len(paths) - 1, min(n, len(paths))).astype(int):
        g = cv2.cvtColor(load_frame(paths[i]), cv2.COLOR_BGR2GRAY)
        lab, nn, area, _ = segment(g, bg, diff_thr)
        for j in range(1, nn):
            ys = np.nonzero(lab == j)[0]
            if area[j] >= min_area and ys.min() > 2 and ys.max() < lab.shape[0] - 3:
                areas.append(area[j])
    return float(np.median(areas))


def detect(gray, bg, unit_area, diff_thr=80, min_area=250):
    """互相接觸的工件連成一塊時，依「面積 / 單顆面積」估計顆數 k，以 k-means 依像素座標切成 k 顆。
    接觸處的暗縫會讓面積偏大，所以用 floor(面積比 + 0.25) 而非四捨五入。"""
    cv2.setRNGSeed(0)
    lab, n, area, diff = segment(gray, bg, diff_thr)
    boxes = []
    for i in range(1, n):
        if area[i] < min_area:
            continue
        ys, xs = np.nonzero(lab == i)
        k = max(1, int(area[i] / unit_area + 0.25))
        if k == 1:
            groups = [np.ones(len(xs), bool)]
        else:
            pts = np.stack([xs, ys], 1).astype(np.float32)
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
            _, lbl, _ = cv2.kmeans(pts, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
            groups = [lbl.ravel() == j for j in range(k)]
        for gmask in groups:
            gx, gy = xs[gmask], ys[gmask]
            if len(gx) < min_area / 2:
                continue
            contrast = float(diff[gy, gx].mean())
            score = float(np.clip(contrast / 130.0, 0.05, 1.0))
            boxes.append([gx.min(), gy.min(), gx.max() + 1, gy.max() + 1, score])
    return np.array(boxes, dtype=np.float64).reshape(-1, 5)


def centers(b):
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], axis=1)


def pair_distance(a, b, v, frame_h, edge=2):
    """上一幀框 a 平移 v 後與這一幀框 b 的距離。框被畫面上下緣裁切時中心不可靠：
    任一方碰到上緣 → 比對下邊緣；碰到下緣 → 比對上邊緣；否則比對中心。"""
    ax = (a[:, 0] + a[:, 2]) / 2 + v[0]
    bx = (b[:, 0] + b[:, 2]) / 2
    a_top, b_top = a[:, 1] <= edge, b[:, 1] <= edge
    a_bot, b_bot = a[:, 3] >= frame_h - edge, b[:, 3] >= frame_h - edge
    top = a_top[:, None] | b_top[None, :]
    bot = (a_bot[:, None] | b_bot[None, :]) & ~top
    ay_c, by_c = (a[:, 1] + a[:, 3]) / 2 + v[1], (b[:, 1] + b[:, 3]) / 2
    dy = by_c[None, :] - ay_c[:, None]
    dy = np.where(top, b[None, :, 3] - (a[:, None, 3] + v[1]), dy)
    dy = np.where(bot, b[None, :, 1] - (a[:, None, 1] + v[1]), dy)
    dx = bx[None, :] - ax[:, None]
    return np.sqrt(dx ** 2 + dy ** 2)


def associate(all_boxes, frame_h, gate_ratio=0.6):
    """回傳每幀每個框的 track id，以及每幀的輸送帶位移估計與歧義次數。"""
    # 先估全域位移：相鄰幀最近鄰（y 方向往下）位移的中位數
    disp = []
    for a, b in zip(all_boxes[:-1], all_boxes[1:]):
        if len(a) and len(b):
            ca, cb = centers(a), centers(b)
            d = cb[None, :, :] - ca[:, None, :]
            dist = np.linalg.norm(d, axis=2)
            dist[d[:, :, 1] < 0] = np.inf   # 只往下
            j = dist.argmin(1)
            ok = np.isfinite(dist[np.arange(len(a)), j])
            disp += list(d[np.arange(len(a))[ok], j[ok]])
    v = np.median(np.array(disp), axis=0) if disp else np.zeros(2)

    sizes = np.concatenate([np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) for b in all_boxes if len(b)])
    med_size = float(np.median(sizes))
    ids, next_id, ambiguous = [], 1, 0
    prev_ids = np.array([], dtype=int)
    for t, b in enumerate(all_boxes):
        cur = np.zeros(len(b), dtype=int)
        if t > 0 and len(all_boxes[t - 1]) and len(b):
            a = all_boxes[t - 1]
            dist = pair_distance(a, b, v, frame_h) / (gate_ratio * np.maximum(
                np.maximum(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]), med_size)[:, None])
            r, c = linear_sum_assignment(np.where(dist < 1, dist, 1e6))
            for i, j in zip(r, c):
                if dist[i, j] < 1:
                    cur[j] = prev_ids[i]
                    # 歧義：同一列或同一行有另一個候選，距離小於這次配對的 1.5 倍（且在閘門內）
                    others_row = np.delete(dist[i], j)
                    others_col = np.delete(dist[:, j], i)
                    lim = max(1.5 * dist[i, j], 0.15)
                    if ((others_row < min(lim, 1)).any()) or ((others_col < min(lim, 1)).any()):
                        ambiguous += 1
        for j in range(len(b)):
            if cur[j] == 0:
                cur[j] = next_id
                next_id += 1
        ids.append(cur)
        prev_ids = cur
    return ids, v, ambiguous


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--diff_thr", type=float, default=80)
    ap.add_argument("--min_area", type=int, default=250)
    ap.add_argument("--vis", type=int, default=6, help="輸出幾張疊圖供人工檢查")
    args = ap.parse_args()

    paths = list_frames(args.frames)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bg = background(paths)
    cv2.imencode(".png", bg.astype(np.uint8))[1].tofile(str(out / "background.png"))

    unit = single_area(paths, bg, args.diff_thr, args.min_area)
    all_boxes = []
    for p in paths:
        g = cv2.cvtColor(load_frame(p), cv2.COLOR_BGR2GRAY)
        all_boxes.append(detect(g, bg, unit, args.diff_thr, args.min_area))
    ids, v, amb = associate(all_boxes, frame_h=bg.shape[0])

    with open(out / "gt.txt", "w") as fg, open(out / "dets.txt", "w") as fd:
        for t, (b, i) in enumerate(zip(all_boxes, ids), start=1):
            for (x1, y1, x2, y2, s), tid in zip(b, i):
                fg.write(f"{t},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},1,1,1\n")
                fd.write(f"{t},-1,{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{s:.4f}\n")
    (out / "frame_index.txt").write_text("\n".join(p.name for p in paths), encoding="utf-8")

    lens = np.bincount(np.concatenate(ids))[1:] if ids else np.array([])
    sizes = np.concatenate([np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) for b in all_boxes if len(b)])
    stats = {"frames": len(paths), "boxes": int(sum(len(b) for b in all_boxes)), "tracks": int(len(lens)),
             "track_len_median": float(np.median(lens)), "track_len_min": int(lens.min()), "track_len_max": int(lens.max()),
             "belt_velocity_px_per_frame": [round(float(x), 2) for x in v],
             "object_size_median_px": float(np.median(sizes)),
             "unit_area_px": unit,
             "ambiguous_gate_events": amb}
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # 疊圖：連續兩幀疊在一起，畫框與 id
    vis_dir = out / "vis"
    vis_dir.mkdir(exist_ok=True)
    for t in np.linspace(1, len(paths) - 1, args.vis).astype(int):
        a = load_frame(paths[t - 1]); b = load_frame(paths[t])
        im = cv2.addWeighted(a, 0.5, b, 0.5, 0)
        for (bx, col, idl) in ((all_boxes[t - 1], (255, 128, 0), ids[t - 1]), (all_boxes[t], (0, 0, 255), ids[t])):
            for (x1, y1, x2, y2, _), tid in zip(bx, idl):
                cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                cv2.putText(im, str(tid), (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.imencode(".jpg", im)[1].tofile(str(vis_dir / f"pair_{t:05d}.jpg"))


if __name__ == "__main__":
    main()
