"""可行性測試：開放詞彙偵測（OWL-ViT／OWLv2，零樣本）在輸送帶錄影上的表現，和自訓 YOLO11s 比較。

- 每段錄影只取測試段（後半部，YOLO 沒看過），每隔 --step 幀取一幀。
- 偵測：只給該工件自己的提示，算不分類別的 AP50／AP50-95、最高召回率、最佳 F1。
- 分類：同時給兩種工件的提示，看對上標準答案的框有多少比例被分到正確類別（軌跡投票的前提）。
用法：python tools/owl_zeroshot_eval.py --models owlvit-b32,owlvit-b16,owlv2-b16 --tiles 1,2
輸出：results/owl/zeroshot.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.conveyor.frames import list_frames, load_frame  # noqa: E402
from src.detect.owl import OwlDetector  # noqa: E402

SEQS = {"peppercorns_03": 380, "cylinders_06": 1751}  # 測試段起始幀
PROMPTS = {
    "peppercorns_03": ["a peppercorn", "a photo of a peppercorn", "a small round seed"],
    "cylinders_06": ["a green cylinder", "a small green plastic cylinder", "a cylinder"],
}


def iou(a, b):
    """a: N×4, b: M×4（xyxy）"""
    iw = np.clip(np.minimum(a[:, None, 2], b[:, 2]) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[:, 3]) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = iw * ih
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


def ap_at(dets, gts, thr):
    """COCO 式 101 點內插 AP（單一類別）。dets: {frame: (N,5)}，gts: {frame: (M,4)}。"""
    recs, n_gt = [], sum(len(g) for g in gts.values())
    for f, g in gts.items():
        d = dets.get(f, np.zeros((0, 5)))
        d = d[np.argsort(-d[:, 4])]
        used = np.zeros(len(g), bool)
        m = iou(d[:, :4], g) if len(d) and len(g) else np.zeros((len(d), len(g)))
        for i in range(len(d)):
            j = -1
            if m.shape[1]:
                cand = np.where(~used & (m[i] >= thr))[0]
                if len(cand):
                    j = cand[np.argmax(m[i, cand])]
                    used[j] = True
            recs.append((d[i, 4], j >= 0))
    if not recs:
        return 0.0, 0.0, 0.0
    recs.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs])
    fp = np.cumsum([not r[1] for r in recs])
    rec, prec = tp / n_gt, tp / (tp + fp)
    prec_env = np.maximum.accumulate(prec[::-1])[::-1]
    ap = np.mean([prec_env[rec >= t].max() if (rec >= t).any() else 0.0 for t in np.linspace(0, 1, 101)])
    f1 = (2 * prec * rec / (prec + rec + 1e-9)).max()
    return float(ap), float(rec.max()), float(f1)


def evaluate(dets, gts):
    ap50, rmax, f1 = ap_at(dets, gts, 0.5)
    ap = np.mean([ap_at(dets, gts, t)[0] for t in np.arange(0.5, 0.96, 0.05)])
    return {"AP50": round(ap50, 4), "AP50_95": round(float(ap), 4), "recall_max": round(rmax, 4), "F1_best": round(f1, 4)}


def load_gt(seq, frames):
    a = np.loadtxt(ROOT / "data/conveyor" / seq / "gt.txt", delimiter=",", ndmin=2)
    out = {}
    for f in frames:
        g = a[a[:, 0] == f][:, 2:6]
        out[f] = np.c_[g[:, :2], g[:, :2] + g[:, 2:]]
    return out


def load_cached(seq, name, frames):
    a = np.loadtxt(ROOT / "data/conveyor" / seq / name, delimiter=",", ndmin=2)
    out = {}
    for f in frames:
        d = a[a[:, 0] == f]
        out[f] = np.c_[d[:, 2:4], d[:, 2:4] + d[:, 4:6], d[:, 6]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="owlvit-b32,owlvit-b16,owlv2-b16")
    ap.add_argument("--tiles", default="1,2")
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "results/owl/zeroshot.json"))
    args = ap.parse_args()

    seq_frames = {}
    for seq, start in SEQS.items():
        paths = list_frames(ROOT / "data/zenodo_tablesort" / seq)
        idx = list(range(start, len(paths) + 1, args.step))           # 1-based，和 gt.txt 一致
        seq_frames[seq] = (idx, [paths[i - 1] for i in idx])
    gts = {s: load_gt(s, idx) for s, (idx, _) in seq_frames.items()}
    imgs = {s: [load_frame(p) for p in ps] for s, (_, ps) in seq_frames.items()}
    print({s: (len(idx), sum(len(g) for g in gts[s].values())) for s, (idx, _) in seq_frames.items()}, "（幀數, 標準答案框數）")

    results = {"step": args.step, "frames": {s: len(v[0]) for s, v in seq_frames.items()}, "rows": []}
    for s, (idx, _) in seq_frames.items():  # 對照：自訓 YOLO11s（同一批幀）
        r = {"model": "YOLO11s（自訓）", "tiles": 1, "seq": s, **evaluate(load_cached(s, "dets_yolo.txt", idx), gts[s])}
        results["rows"].append(r)
        print(r)

    both = {"peppercorns": PROMPTS["peppercorns_03"], "cylinders": PROMPTS["cylinders_06"]}
    true_cls = {"peppercorns_03": 0, "cylinders_06": 1}
    for m in args.models.split(","):
        det = OwlDetector(m)
        for tiles in [int(t) for t in args.tiles.split(",")]:
            for s, (idx, _) in seq_frames.items():
                # 偵測：只給自己的提示
                det.set_prompts({"part": PROMPTS[s]})
                det(imgs[s][0], tiles=tiles)  # 暖機
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                dets = {f: det(im, tiles=tiles)[:, :5] for f, im in zip(idx, imgs[s])}
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) / len(idx) * 1000
                # 分類：兩種提示一起給，對上標準答案（IoU≥0.5）的框分到哪一類
                det.set_prompts(both)
                n_ok = n = 0
                for f, im in zip(idx, imgs[s]):
                    d = det(im, tiles=tiles)
                    d = d[d[:, 4] >= 0.05]
                    if len(d) and len(gts[s][f]):
                        hit = iou(d[:, :4], gts[s][f]).max(1) >= 0.5
                        n += int(hit.sum())
                        n_ok += int((d[hit, 5] == true_cls[s]).sum())
                r = {"model": m, "tiles": tiles, "seq": s, **evaluate(dets, gts[s]), "ms_per_frame": round(ms, 1),
                     "cls_acc": round(n_ok / n, 4) if n else None, "cls_n": n}
                results["rows"].append(r)
                print(r, flush=True)
        del det
        torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→", args.out)


if __name__ == "__main__":
    main()
