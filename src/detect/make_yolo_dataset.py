"""把輸送帶自動標註（gt.txt）轉成 YOLO 訓練格式。

依時間切分：每段錄影前 train_frac 的幀當訓練／驗證，後段完全不參與訓練（留給偵測與追蹤評估）。
訓練部分再以每 10 幀抽 1 幀當驗證集（時間上相鄰的幀幾乎相同，隨機切分會高估）。

用法：python -m src.detect.make_yolo_dataset --seqs peppercorns_03 [cylinders_06 ...]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.conveyor.frames import list_frames, load_frame

ROOT = Path(__file__).resolve().parents[2]
CLASSES = {"peppercorns": 0, "cylinders": 1, "balls": 2, "wheat": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--train_frac", type=float, default=0.5)
    ap.add_argument("--out", default=str(ROOT / "data" / "yolo_conveyor"))
    args = ap.parse_args()

    out = Path(args.out)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    used = set()
    for seq in args.seqs:
        cls = CLASSES[seq.split("_")[0]]
        used.add(cls)
        frames = list_frames(ROOT / "data" / "zenodo_tablesort" / seq)
        gt = np.loadtxt(ROOT / "data" / "conveyor" / seq / "gt.txt", delimiter=",", ndmin=2)
        n = len(frames)
        n_train = int(n * args.train_frac)
        for i, p in enumerate(frames, start=1):
            split = "test" if i > n_train else ("val" if i % 10 == 0 else "train")
            im = load_frame(p)
            h, w = im.shape[:2]
            name = f"{seq}_{i:05d}"
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(out / "images" / split / f"{name}.jpg"))
            rows = gt[gt[:, 0] == i]
            lines = [f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                     for x, y, bw, bh in rows[:, 2:6]]
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
        print(seq, "frames", n, "train+val", n_train, "test", n - n_train)
    names = {v: k for k, v in CLASSES.items()}
    yaml = [f"path: {out.as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {names[i]}" for i in sorted(CLASSES.values())]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
