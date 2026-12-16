"""並排比較影片：左＝原版 ByteTrack，右＝改良版。同一段錄影、同一個偵測器。

用法：python -m tools.make_compare_video --seq peppercorns_03 --speed 2 --detector yolo --out figures/compare_2x.mp4
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.app.pipeline import MonitorConfig, ThresholdDetector, YoloDetector, iter_tablesort, run_monitor  # noqa: E402
from src.conveyor.frames import list_frames, load_frame  # noqa: E402
from src.tracker import TrackerConfig  # noqa: E402

FONT = "C:/Windows/Fonts/msjhbd.ttc"


def title_bar(width, text, sub):
    bar = Image.new("RGB", (width, 70), (255, 255, 255))
    d = ImageDraw.Draw(bar)
    d.text((14, 6), text, font=ImageFont.truetype(FONT, 28), fill=(25, 25, 25))
    d.text((14, 42), sub, font=ImageFont.truetype(FONT, 18), fill=(102, 102, 102))
    return cv2.cvtColor(np.array(bar), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="peppercorns_03")
    ap.add_argument("--speed", type=int, default=2)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--max_frames", type=int, default=300)
    ap.add_argument("--detector", choices=["yolo", "threshold"], default="yolo")
    ap.add_argument("--out", default=str(ROOT / "figures" / "compare.mp4"))
    ap.add_argument("--play_fps", type=float, default=20)
    args = ap.parse_args()

    folder = ROOT / "data" / "zenodo_tablesort" / args.seq
    paths = list_frames(folder)
    det = YoloDetector(ROOT / "weights" / "conveyor_yolo11s.pt") if args.detector == "yolo" else \
        ThresholdDetector([load_frame(paths[i]) for i in range(0, len(paths), 20)])
    fps = 192.9 / args.speed
    sides = {}
    for key, opts, label in (("orig", {}, "原版 ByteTrack"),
                             ("ours", dict(belt_prior=True, assoc="center", shape_from_det=True), "改良版（輸送帶速度先驗＋中心距離）")):
        frames_out = []
        cfg = MonitorConfig(fps=fps, tracker=TrackerConfig(frame_rate=fps, **opts))
        res = run_monitor(iter_tablesort(folder, start=args.start, step=args.speed, max_frames=args.max_frames),
                          det, cfg, writer=frames_out.append)
        sides[key] = (frames_out, label, res)
        print(label, "count", len(res.events))

    import tempfile
    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    fo, lo, ro = sides["orig"]
    fn, ln, rn = sides["ours"]
    h, w = fo[0].shape[:2]
    sub = f"胡椒粒錄影 {args.speed} 倍速（{fps:.0f} fps），同一個偵測器"
    bars = [title_bar(w, lo, sub), title_bar(w, ln, sub)]
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), args.play_fps, (w * 2 + 10, h + 70))
    for a, b in zip(fo, fn):
        left = np.vstack([bars[0], a])
        right = np.vstack([bars[1], b])
        vw.write(np.hstack([left, np.full((h + 70, 10, 3), 255, np.uint8), right]))
    vw.release()
    import imageio_ffmpeg
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp2 = tmp.with_name("h264.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(tmp), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "22", str(tmp2)], check=True)
    import shutil
    shutil.move(str(tmp2), str(out))
    print("saved", out)


if __name__ == "__main__":
    main()
