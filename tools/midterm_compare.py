"""期中 vs 期末：期中專題的螺絲掉落影片，同一個 OWLv2 偵測器，比較「每幀各自計數」與「加上改良版追蹤」的數量穩定度。

影片沒有標註，只比較穩定度：後半段（螺絲已落定）每幀數量的平均，以及相鄰兩幀數量差的平均。
用法：python tools/midterm_compare.py   → results/midterm_compare.json
需要 data/samples/screws_falling.mp4（期中專題 scripts/get_demo_video.sh 下載的 Mixkit #32822）。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.app.app as A  # noqa: E402

SCENE = "螺絲掉落（期中專題影片）"


def main():
    _, (pf, mon), fps = A.run_sides(SCENE, ["perframe", A.IMPROVED], 1, 1000, A.SCREW_PROMPT)
    left = [r["n"] for r in pf.per_frame]
    right = [r["n_tracks"] for r in mon.per_frame]
    out = {"video": "screws_falling.mp4（Mixkit #32822，期中專題 Demo 影片）", "frames": len(left), "fps": fps,
           "prompt": A.SCREW_PROMPT, "owl_raw_threshold": A.SCREW_RAW_THR,
           "perframe": dict(zip(("mean", "mean_abs_diff"), A._jitter(left))),
           "tracked": dict(zip(("mean", "mean_abs_diff"), A._jitter(right))),
           "track_ids": len({t[0] for r in mon.per_frame for t in r["tracks"]})}
    dst = ROOT / "results" / "midterm_compare.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
