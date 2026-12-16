"""以訓練好的 YOLO 偵測輸送帶錄影，存成 MOT 格式偵測快取（低信心框也保留，給 ByteTrack 第二階段用）。

用法：python -m src.detect.yolo_conveyor --weights runs/detect/pepper_v1/weights/best.pt --seq peppercorns_03
輸出：data/conveyor/<seq>/dets_yolo.txt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from ultralytics import YOLO

from src.conveyor.frames import list_frames, load_frame

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=1152)
    ap.add_argument("--name", default="dets_yolo.txt")
    args = ap.parse_args()

    model = YOLO(args.weights)
    frames = list_frames(ROOT / "data" / "zenodo_tablesort" / args.seq)
    rows, t0 = [], time.time()
    for i, p in enumerate(frames, start=1):
        r = model.predict(load_frame(p), imgsz=args.imgsz, conf=args.conf, iou=0.6, verbose=False, half=True)[0]
        for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            rows.append(f"{i},-1,{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{s:.4f}")
    dt = time.time() - t0
    out = ROOT / "data" / "conveyor" / args.seq / args.name
    out.write_text("\n".join(rows) + "\n")
    print(f"{args.seq}: {len(frames)} frames, {len(rows)} dets, {len(frames) / dt:.1f} FPS（含讀圖與去馬賽克）→ {out}")


if __name__ == "__main__":
    main()
