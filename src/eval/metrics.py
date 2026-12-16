"""追蹤指標：直接呼叫 TrackEval（官方 HOTA／CLEAR／Identity 實作），資料放在記憶體中。

gt、pred 格式：{frame(int, 從 1 起): [(id, x1, y1, x2, y2), ...]}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "third_party" / "TrackEval"))
# TrackEval 仍使用 NumPy 1.24 已移除的別名
import warnings  # noqa: E402

with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    for _name, _typ in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, _name):
            setattr(np, _name, _typ)
from trackeval.metrics import CLEAR, HOTA, Identity  # noqa: E402


def _ious(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def build_trackeval_data(gt, pred, num_frames):
    gt_map, tr_map = {}, {}
    for d, m in ((gt, gt_map), (pred, tr_map)):
        for f in range(1, num_frames + 1):
            for row in d.get(f, []):
                m.setdefault(row[0], len(m))
    data = {"num_timesteps": num_frames, "num_gt_ids": len(gt_map), "num_tracker_ids": len(tr_map),
            "gt_ids": [], "tracker_ids": [], "similarity_scores": [], "num_gt_dets": 0, "num_tracker_dets": 0}
    for f in range(1, num_frames + 1):
        g = gt.get(f, [])
        p = pred.get(f, [])
        data["gt_ids"].append(np.array([gt_map[r[0]] for r in g], dtype=int))
        data["tracker_ids"].append(np.array([tr_map[r[0]] for r in p], dtype=int))
        data["similarity_scores"].append(_ious([r[1:5] for r in g], [r[1:5] for r in p]))
        data["num_gt_dets"] += len(g)
        data["num_tracker_dets"] += len(p)
    return data


def evaluate(gt, pred, num_frames):
    data = build_trackeval_data(gt, pred, num_frames)
    cfg = {"PRINT_CONFIG": False}
    h = HOTA().eval_sequence(data)
    c = CLEAR(cfg).eval_sequence(data)
    i = Identity(cfg).eval_sequence(data)
    return {
        "HOTA": float(np.mean(h["HOTA"])) * 100,
        "DetA": float(np.mean(h["DetA"])) * 100,
        "AssA": float(np.mean(h["AssA"])) * 100,
        "MOTA": c["MOTA"] * 100,
        "IDF1": i["IDF1"] * 100,
        "IDSW": int(c["IDSW"]),
        "Frag": int(c["Frag"]),
        "MT": int(c["MT"]),
        "ML": int(c["ML"]),
        "GT_IDs": data["num_gt_ids"],
        "Pred_IDs": data["num_tracker_ids"],
    }
