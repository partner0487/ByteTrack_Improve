"""診斷計數多出來的來源：被計數的每條軌跡，逐幀和標準答案配對（IoU ≥ 0.3），歸成
- 正確：對到一個還沒被數過的標準答案工件
- 重複：對到的工件已經被另一條軌跡數過（軌跡斷掉又重新開始）
- 誤判：整條軌跡幾乎對不到任何標準答案（非工件，例如碎屑、陰影）

用法：python tools/diagnose_overcount.py --seq peppercorns_03 --dets dets_owlv2.txt --start 380 --skips 1,2,4,6
輸出：results/owl/overcount_<seq>.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.conveyor_bench import TRACKERS, count_tracks, load_mot, run_tracker, subsample  # noqa: E402
from src.tracker import TrackerConfig  # noqa: E402
from tools.owl_zeroshot_eval import iou  # noqa: E402

H, NATIVE = 864, 192.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--dets", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--skips", default="1,2,4,6")
    args = ap.parse_args()

    d = ROOT / "data/conveyor" / args.seq
    gt_full, det_full = load_mot(d / "gt.txt", "gt"), load_mot(d / args.dets, "det")
    n_full = len((d / "frame_index.txt").read_text(encoding="utf-8").splitlines())
    s0 = args.start - 1
    gt_full = {f - s0: v for f, v in gt_full.items() if f > s0}
    det_full = {f - s0: v for f, v in det_full.items() if f > s0}
    n_full -= s0
    line_y = H * 0.75
    out = {}
    for k in [int(x) for x in args.skips.split(",")]:
        gt, dets, n = subsample(gt_full, det_full, n_full, k)
        cfg = TrackerConfig(frame_rate=NATIVE / k, **TRACKERS["+belt+center"])
        pred, tracks = run_tracker(cfg, dets, n)
        # 每條軌跡逐幀對到哪個標準答案 ID
        votes = {}
        for f, rows in pred.items():
            g = gt.get(f, [])
            if not rows or not g:
                continue
            m = iou(np.array([r[1:] for r in rows]), np.array([r[1:] for r in g]))
            for i, r in enumerate(rows):
                j = int(np.argmax(m[i]))
                votes.setdefault(r[0], Counter())[g[j][0] if m[i, j] >= 0.3 else None] += 1
        counted = [t for t in tracks if count_tracks([t], line_y, predictive=True, exit_y=H * 0.95)]
        seen, cat = set(), Counter()
        detail = []
        for t in sorted(counted, key=lambda t: t.history[0][0] if t.history else 0):
            v = votes.get(t.track_id, Counter())
            hits = {g: c for g, c in v.items() if g is not None}
            tot = sum(v.values())
            if not hits or sum(hits.values()) < 0.3 * max(tot, 1):
                cat["誤判"] += 1
                detail.append({"track": t.track_id, "type": "誤判", "frames": tot})
                continue
            g = max(hits, key=hits.get)
            if g in seen:
                cat["重複"] += 1
                detail.append({"track": t.track_id, "type": "重複", "gt": int(g), "frames": tot})
            else:
                cat["正確"] += 1
                seen.add(g)
        out[k] = {"counted": len(counted), **cat, "detail": detail}
        print(f"{args.seq} {args.dets} {k}×: 計數 {len(counted)} → {dict(cat)}")
    p = ROOT / "results/owl" / f"overcount_{args.seq}_{Path(args.dets).stem}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
