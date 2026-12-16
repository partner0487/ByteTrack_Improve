"""以 ByteTrack 官方 ablation 權重（YOLOX-X，MOT17 前半＋CrowdHuman 訓練）偵測 MOT17 後半段，
存成偵測快取（信心 >= 0.1 全部保留），之後各追蹤器設定共用同一份偵測。

同時輸出後半段的標準答案與 seqinfo，供 TrackEval 使用（與官方 convert_mot17_to_coco.py 相同切法）。

用法：python -m src.detect.yolox_mot17 --ckpt weights/bytetrack_ablation.pth.tar
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "ByteTrack"))

from yolox.data.data_augment import preproc  # noqa: E402
from yolox.exp import get_exp  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "weights" / "bytetrack_ablation.pth.tar"))
    ap.add_argument("--mot", default=str(ROOT / "data" / "MOT17" / "MOT17" / "train"))
    ap.add_argument("--out", default=str(ROOT / "data" / "mot17_val"))
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--nms", type=float, default=0.7)
    args = ap.parse_args()

    exp = get_exp(str(ROOT / "third_party" / "ByteTrack" / "exps" / "example" / "mot" / "yolox_x_ablation.py"), None)
    model = exp.get_model().cuda().eval()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model = model.half()
    test_size = exp.test_size

    out = Path(args.out)
    for seq in sorted(Path(args.mot).glob("MOT17-*-FRCNN")):
        imgs = sorted((seq / "img1").glob("*.jpg"))
        n = len(imgs)
        lo, hi = n // 2 + 1, n - 1               # 0-indexed 影像範圍（官方 val_half）
        name = seq.name
        d = out / name
        (d / "gt").mkdir(parents=True, exist_ok=True)

        # 標準答案：幀號重新從 1 起算
        gt = np.loadtxt(seq / "gt" / "gt.txt", delimiter=",", ndmin=2)
        keep = (gt[:, 0] - 1 >= lo) & (gt[:, 0] - 1 <= hi)
        g = gt[keep].copy()
        g[:, 0] -= lo
        np.savetxt(d / "gt" / "gt.txt", g, fmt="%d,%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%.5f")
        ini = (seq / "seqinfo.ini").read_text()
        ini = "\n".join(f"seqLength={hi - lo + 1}" if l.startswith("seqLength") else l for l in ini.splitlines())
        (d / "seqinfo.ini").write_text(ini + "\n")

        rows = []
        with torch.no_grad():
            for fid, i in enumerate(range(lo, hi + 1), start=1):
                img = imread(imgs[i])
                x, ratio = preproc(img, test_size, MEAN, STD)
                x = torch.from_numpy(x).unsqueeze(0).cuda().half()
                o = postprocess(model(x), 1, args.conf, args.nms)[0]
                if o is None:
                    continue
                o = o.float().cpu().numpy()
                b = o[:, :4] / ratio
                s = o[:, 4] * o[:, 5]
                for (x1, y1, x2, y2), sc in zip(b, s):
                    rows.append(f"{fid},-1,{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{sc:.5f}")
        (d / "dets.txt").write_text("\n".join(rows) + "\n")
        print(name, "frames", hi - lo + 1, "dets", len(rows))


if __name__ == "__main__":
    main()
