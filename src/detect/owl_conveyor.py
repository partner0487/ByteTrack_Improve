"""以開放詞彙偵測器（OWLv2，零樣本）偵測輸送帶錄影，存成 MOT 格式偵測快取，並做分數校正。

OWLv2 的分數集中在 0.05–0.3，和 ByteTrack 的門檻（高信心 0.5、新軌跡 0.6、低信心下限 0.1）尺度不同。
校正：在前半段（測試不使用）找出 F1 最高的分數門檻 t*，把分數線性縮放成 s' = min(1, s × 0.6 / t*)，
讓「最佳 F1 以上的框」剛好能建立新軌跡，比它低的框落在 ByteTrack 第二階段的低信心區間。

用法：python -m src.detect.owl_conveyor --seq peppercorns_03 --start 380
輸出：data/conveyor/<seq>/dets_owlv2_raw.txt（原始分數）、dets_owlv2.txt（校正後）、owlv2_calib.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.conveyor.frames import list_frames, load_frame
from src.detect.owl import OwlDetector

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = {
    "peppercorns_03": ["a peppercorn", "a photo of a peppercorn", "a small round seed"],
    "cylinders_06": ["a green cylinder", "a small green plastic cylinder", "a cylinder"],
}
TARGET = 0.6  # 對應 ByteTrack 新軌跡門檻（track_thresh + 0.1）


def best_f1_threshold(dets, gt, frames, iou_thr=0.5):
    """dets/gt: MOT 陣列；回傳 (t*, F1, P, R)。用貪婪配對逐幀算 TP。"""
    from tools.owl_zeroshot_eval import iou
    rec = []
    n_gt = 0
    for f in frames:
        g = gt[gt[:, 0] == f][:, 2:6]
        g = np.c_[g[:, :2], g[:, :2] + g[:, 2:]]
        d = dets[dets[:, 0] == f]
        d = d[np.argsort(-d[:, 6])]
        n_gt += len(g)
        used = np.zeros(len(g), bool)
        m = iou(np.c_[d[:, 2:4], d[:, 2:4] + d[:, 4:6]], g) if len(d) and len(g) else np.zeros((len(d), len(g)))
        for i in range(len(d)):
            ok = False
            if m.shape[1]:
                c = np.where(~used & (m[i] >= iou_thr))[0]
                if len(c):
                    used[c[np.argmax(m[i, c])]] = True
                    ok = True
            rec.append((d[i, 6], ok))
    rec.sort(key=lambda r: -r[0])
    s = np.array([r[0] for r in rec])
    tp = np.cumsum([r[1] for r in rec])
    prec, recall = tp / np.arange(1, len(rec) + 1), tp / n_gt
    f1 = 2 * prec * recall / (prec + recall + 1e-9)
    i = int(np.argmax(f1))
    return float(s[i]), float(f1[i]), float(prec[i]), float(recall[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--start", type=int, required=True, help="測試段起始幀；之前的幀用來校正分數")
    ap.add_argument("--model", default="owlv2-b16")
    ap.add_argument("--tiles", type=int, default=1)
    ap.add_argument("--calib_step", type=int, default=3)
    args = ap.parse_args()

    out_dir = ROOT / "data" / "conveyor" / args.seq
    raw_path = out_dir / "dets_owlv2_raw.txt"
    frames = list_frames(ROOT / "data" / "zenodo_tablesort" / args.seq)
    if not raw_path.exists():
        det = OwlDetector(args.model)
        det.set_prompts({"part": PROMPTS[args.seq]})
        rows, t0 = [], time.time()
        for i, p in enumerate(frames, start=1):
            for x1, y1, x2, y2, s, _ in det(load_frame(p), tiles=args.tiles, threshold=0.005):
                rows.append(f"{i},-1,{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{s:.5f}")
        dt = time.time() - t0
        raw_path.write_text("\n".join(rows) + "\n")
        print(f"{args.seq}: {len(frames)} frames, {len(rows)} dets, {len(frames) / dt:.1f} FPS（含讀圖與去馬賽克）")

    raw = np.loadtxt(raw_path, delimiter=",", ndmin=2)
    gt = np.loadtxt(out_dir / "gt.txt", delimiter=",", ndmin=2)
    calib_frames = list(range(1, args.start, args.calib_step))
    t, f1, p, r = best_f1_threshold(raw, gt, calib_frames)
    scale = TARGET / t
    cal = raw.copy()
    cal[:, 6] = np.minimum(1.0, raw[:, 6] * scale)
    cal = cal[cal[:, 6] >= 0.05]
    np.savetxt(out_dir / "dets_owlv2.txt", cal, fmt=["%d", "%d", "%.1f", "%.1f", "%.1f", "%.1f", "%.4f"], delimiter=",")
    info = {"model": args.model, "prompts": PROMPTS[args.seq], "calib_frames": len(calib_frames),
            "best_f1_threshold": t, "F1": f1, "P": p, "R": r, "scale": scale}
    (out_dir / "owlv2_calib.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
