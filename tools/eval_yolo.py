"""在測試集（每段錄影後半部，未參與訓練）評估 YOLO，逐類別輸出到 results/yolo_mix_test.json。

用法：python tools/eval_yolo.py --weights weights/conveyor_yolo11s.pt
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
NAMES_ZH = {"peppercorns": "胡椒粒", "cylinders": "圓柱"}


def count(split_dir, prefix=None):
    files = [p for p in (split_dir).glob("*.txt") if prefix is None or p.name.startswith(prefix)]
    n_box = sum(len([l for l in p.read_text().splitlines() if l.strip()]) for p in files)
    return len(files), n_box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo_conveyor_mix" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=1152)
    ap.add_argument("--out", default=str(ROOT / "results" / "yolo_mix_test.json"))
    args = ap.parse_args()

    ds = Path(args.data).parent
    m = YOLO(args.weights).val(data=args.data, split="test", imgsz=args.imgsz, batch=8, plots=False, verbose=False)
    names = m.names
    rows = []
    for i, c in enumerate(m.box.ap_class_index):
        en = names[int(c)]
        n_img, n_box = count(ds / "labels" / "test", en)
        rows.append({"name": NAMES_ZH.get(en, en), "images": n_img, "instances": n_box,
                     "P": float(m.box.p[i]), "R": float(m.box.r[i]),
                     "mAP50": float(m.box.ap50[i]), "mAP50_95": float(m.box.ap[i])})
    n_img, n_box = count(ds / "labels" / "test")
    rows.append({"name": "全部", "images": n_img, "instances": n_box, "P": float(m.box.mp), "R": float(m.box.mr),
                 "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)})
    out = {"weights": str(args.weights), "n_train": count(ds / "labels" / "train")[0],
           "n_val": count(ds / "labels" / "val")[0], "n_test": n_img, "rows": rows,
           "speed_ms": {k: round(v, 2) for k, v in m.speed.items()}}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
