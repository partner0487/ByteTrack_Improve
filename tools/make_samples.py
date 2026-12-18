"""產生介面的範例影片 data/samples/（不放進 git）。

- MOT17-02／04／09：由 MOT17 train 影格轉成 1280×720、30 fps 的 mp4（需先下載 MOT17，見 README）
- screws_falling.mp4：期中專題的 Demo 影片，Mixkit #32822「Screws falling to a mat」
  （Mixkit Stock Video Free License，不允許轉散布原檔，所以由此腳本自行下載；轉檔方式與期中 scripts/get_demo_video.sh 相同）

用法：python tools/make_samples.py
"""
import subprocess
import urllib.request
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "samples"
MOT = ROOT / "data" / "MOT17" / "MOT17" / "train"
FF = imageio_ffmpeg.get_ffmpeg_exe()
MOT_CLIPS = {"02": 450, "04": 450, "09": 300}      # 序列 → 幀數
MIXKIT = "https://assets.mixkit.co/videos/32822/32822-720.mp4"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for seq, n in MOT_CLIPS.items():
        dst = OUT / f"MOT17-{seq}_people.mp4"
        src = MOT / f"MOT17-{seq}-FRCNN" / "img1" / "%06d.jpg"
        if dst.exists():
            print("skip", dst.name)
            continue
        subprocess.run([FF, "-loglevel", "error", "-y", "-framerate", "30", "-start_number", "1", "-i", str(src),
                        "-frames:v", str(n), "-vf", "scale=1280:720", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "20", str(dst)], check=True)
        print("saved", dst.name)
    dst = OUT / "screws_falling.mp4"
    if not dst.exists():
        raw = OUT / "mixkit_32822_720.mp4"
        req = urllib.request.Request(MIXKIT, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r:
            raw.write_bytes(r.read())
        subprocess.run([FF, "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-profile:v", "main",
                        "-pix_fmt", "yuv420p", "-crf", "20", "-g", "25", "-r", "25", "-an", "-movflags", "+faststart",
                        str(dst)], check=True)
        raw.unlink()
        print("saved", dst.name)
    else:
        print("skip", dst.name)


if __name__ == "__main__":
    main()
