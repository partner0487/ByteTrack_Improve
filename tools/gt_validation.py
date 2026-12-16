"""自動標準答案 vs 資料集作者軌跡（Zenodo tracks_*.csv）的比較，輸出 results/gt_validation.json。

作者的 CSV 每兩欄是一條軌跡（X、Y），列是軌跡內的第幾個點，沒有全域幀號，
因此只能比較軌跡數量與長度分布。
用法：python tools/gt_validation.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEQS = {"peppercorns_03": "胡椒粒", "cylinders_06": "圓柱"}

out = {}
for seq, name in SEQS.items():
    csv = ROOT / "data" / "zenodo_tablesort" / f"tracks_{seq}.csv"
    gt = ROOT / "data" / "conveyor" / seq / "gt.txt"
    if not (csv.exists() and gt.exists()):
        continue
    a = pd.read_csv(csv)
    la = (~np.isnan(a.filter(like="_X").values)).sum(0)
    la = la[la > 0]
    g = np.loadtxt(gt, delimiter=",")
    _, lo = np.unique(g[:, 1], return_counts=True)
    st = json.loads((gt.parent / "stats.json").read_text(encoding="utf-8"))
    out[seq] = {"name": name, "ours": int(len(lo)), "author": int(len(la)),
                "ours_ge3": int((lo >= 3).sum()), "author_ge3": int((la >= 3).sum()),
                "ours_ge15": int((lo >= 15).sum()), "author_ge15": int((la >= 15).sum()),
                "ours_median": float(np.median(lo)), "author_median": float(np.median(la)),
                "ambiguous": int(st["ambiguous_gate_events"]), "links": int(st["boxes"] - st["tracks"])}
(ROOT / "results" / "gt_validation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
