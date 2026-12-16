"""MOT17 後半段（官方 val_half）：只用高信心框 vs 完整 ByteTrack，以 TrackEval 官方 MOTChallenge 流程評估。

偵測快取由 src.detect.yolox_mot17 產生。追蹤參數照 ByteTrack 官方消融實驗：
track_thresh 0.6、match_thresh 0.9、track_buffer 30、min_box_area 100、濾掉寬高比 > 1.6 的框。

用法：python -m src.experiments.mot17_eval
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import metrics as _m  # noqa: F401,E402  （套用 NumPy 別名修補）
from src.tracker import BYTETracker, TrackerConfig  # noqa: E402

import trackeval  # noqa: E402

VARIANTS = {
    "high_only": dict(high_only=True),
    "bytetrack": dict(),
}


def run(seq_dir: Path, cfg: TrackerConfig):
    dets = np.loadtxt(seq_dir / "dets.txt", delimiter=",", ndmin=2)
    n = int([l for l in (seq_dir / "seqinfo.ini").read_text().splitlines() if l.startswith("seqLength")][0].split("=")[1])
    trk = BYTETracker(cfg)
    lines = []
    for f in range(1, n + 1):
        d = dets[dets[:, 0] == f]
        boxes = np.c_[d[:, 2], d[:, 3], d[:, 2] + d[:, 4], d[:, 3] + d[:, 5], d[:, 6]] if len(d) else np.zeros((0, 5))
        for t in trk.update(boxes):
            x, y, w, h = t.tlwh
            if w * h > 100 and w / h <= 1.6:
                lines.append(f"{f},{t.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{t.score:.4f},-1,-1,-1")
    return n, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "mot17_val"))
    ap.add_argument("--out", default=str(ROOT / "results" / "mot17"))
    ap.add_argument("--track_thresh", type=float, default=0.6)
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    seqs = sorted(p for p in data.iterdir() if p.is_dir())
    seq_info = {}
    for name, opts in VARIANTS.items():
        d = out / name / "data"
        d.mkdir(parents=True, exist_ok=True)
        for s in seqs:
            cfg = TrackerConfig(track_thresh=args.track_thresh, match_thresh=0.9, track_buffer=30, frame_rate=30, **opts)
            n, lines = run(s, cfg)
            seq_info[s.name] = n
            (d / f"{s.name}.txt").write_text("\n".join(lines) + "\n")

    ev_cfg = trackeval.Evaluator.get_default_eval_config()
    ev_cfg.update({"PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                   "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False, "USE_PARALLEL": False})
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({"GT_FOLDER": str(data), "TRACKERS_FOLDER": str(out), "SKIP_SPLIT_FOL": True,
                   "SEQ_INFO": seq_info, "BENCHMARK": "MOT17", "TRACKERS_TO_EVAL": list(VARIANTS),
                   "PRINT_CONFIG": False})
    evaluator = trackeval.Evaluator(ev_cfg)
    res, _ = evaluator.evaluate([trackeval.datasets.MotChallenge2DBox(ds_cfg)],
                                [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
                                 trackeval.metrics.Identity({"PRINT_CONFIG": False})])
    rows = []
    for name in VARIANTS:
        for seq in list(seq_info) + ["COMBINED_SEQ"]:
            r = res["MotChallenge2DBox"][name][seq]["pedestrian"]
            rows.append({"tracker": name, "seq": seq,
                         "HOTA": np.mean(r["HOTA"]["HOTA"]) * 100, "AssA": np.mean(r["HOTA"]["AssA"]) * 100,
                         "DetA": np.mean(r["HOTA"]["DetA"]) * 100,
                         "MOTA": r["CLEAR"]["MOTA"] * 100, "IDF1": r["Identity"]["IDF1"] * 100,
                         "IDSW": int(r["CLEAR"]["IDSW"]), "Frag": int(r["CLEAR"]["Frag"]),
                         "FP": int(r["CLEAR"]["CLR_FP"]), "FN": int(r["CLEAR"]["CLR_FN"]),
                         "MT": int(r["CLEAR"]["MT"]), "ML": int(r["CLEAR"]["ML"])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "mot17_val.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(df[df.seq == "COMBINED_SEQ"].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
