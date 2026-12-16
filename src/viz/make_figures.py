"""報告／簡報用圖表（靜態 PNG）。

編碼規則（所有圖一致）：
  顏色 = 方法：改良版 藍、+輸送帶速度 青綠、原版 ByteTrack 橘
  虛線／斜線網底 = 只用高信心框（沒有低信心框接回）
用法：python -m src.viz.make_figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
C = {"improved": "#257de0", "belt": "#00b894", "official": "#f47230"}
NAMES = {"improved": "改良版（速度先驗＋中心距離）", "belt": "只加輸送帶速度先驗", "official": "原版 ByteTrack"}
MAP = {"+belt+center": "improved", "+belt": "belt", "bytetrack": "official"}

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "sans-serif"], "font.size": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "legend.labelcolor": INK,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", color=INK, fontsize=10)


def fig_speed(df, out_name="fig1_speed.png", unit="顆", source="Zenodo Tablesort 胡椒粒錄影第 3 段"):
    d = df[(df.band == 0) & (df["drop"] == 0)]
    n_gt = int(d.count_gt.iloc[0])
    off = d[d.tracker == "bytetrack"].count_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, title, ylabel in ((axes[0], "count_err_pct", "計數誤差（越低越好）", "計數誤差 (%)"),
                                   (axes[1], "HOTA", "追蹤品質 HOTA（越高越好）", "HOTA")):
        for key in ("official", "belt", "improved"):
            tr = [k for k, v in MAP.items() if v == key][0]
            s = d[d.tracker == tr].sort_values("speed_x")
            ax.plot(s.speed_x, s[col], color=C[key], lw=2, marker="o", ms=6,
                    markeredgecolor=SURF, markeredgewidth=1.5, label=NAMES[key])
        ax.set_title(title)
        ax.set_xlabel("輸送帶速度（相對於錄影原速 ×倍）")
        ax.set_ylabel(ylabel)
        ax.set_xticks([1, 2, 3, 4, 6, 8])
        ax.set_ylim(0, 105)
    # 直接標註：線段末端（8 倍速）的數值，標在線的右側，不和線重疊
    for tr in ("+belt+center", "+belt"):
        v = d[d.tracker == tr].set_index("speed_x").count_err_pct[8]
        axes[0].annotate(f"{v:.1f}%", (8, v), xytext=(7, 0), textcoords="offset points", ha="left", va="center",
                         color=INK, fontsize=10)
    axes[0].set_xlim(0.6, 9.0)
    axes[0].annotate(f"原版：{n_gt} {unit}只數到 {int(off.min())}～{int(off.max())} {unit}", (2, 99.4), xytext=(0, -16),
                     textcoords="offset points", color=INK, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.text(0.0, -0.04, f"資料：{source}（192.9 fps，{n_gt} {unit}通過計數線）。"
             "速度以抽幀模擬，無遮擋、無偵測擾動。", color=INK2, fontsize=9)
    fig.savefig(OUT / out_name)
    plt.close(fig)


def fig_drop(df):
    d = df[(df.band == 0) & (df.speed_x == 1)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, title, ylabel in ((axes[0], "HOTA", "追蹤品質 HOTA（越高越好）", "HOTA"),
                                   (axes[1], "Frag", "軌跡中斷次數 Frag（越低越好）", "中斷次數")):
        for tr, ls, lab in (("+belt+center", "-", "改良版＋低信心框接回（完整 ByteTrack）"),
                            ("+belt+center/high_only", "--", "改良版・只用高信心框")):
            s = d[d.tracker == tr].sort_values("drop")
            ax.plot(s["drop"] * 100, s[col], color=C["improved"], lw=2, ls=ls, marker="o", ms=6,
                    markeredgecolor=SURF, markeredgewidth=1.5, label=lab)
        ax.set_title(title)
        ax.set_xlabel("隨機刪除的偵測框比例 (%)，其餘框信心分數隨機下降")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 10, 20, 30])
    axes[0].set_ylim(40, 100)
    axes[1].set_ylim(0, 700)
    s_full = d[d.tracker == "+belt+center"].set_index("drop")
    s_high = d[d.tracker == "+belt+center/high_only"].set_index("drop")
    axes[1].annotate(f"−{100 * (1 - s_full.Frag[0.1] / s_high.Frag[0.1]):.0f}%", (10, (s_full.Frag[0.1] + s_high.Frag[0.1]) / 2),
                     xytext=(8, 0), textcoords="offset points", color=INK, fontsize=10, va="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.text(0.0, -0.04, "資料：胡椒粒錄影原速（192.9 fps），無遮擋。被保留的框信心分數減去 |N(0, 0.3)|，"
             "部分落到低信心區間，正是 ByteTrack 第二階段要接回的對象。", color=INK2, fontsize=9)
    fig.savefig(OUT / "fig2_low_score.png")
    plt.close(fig)


def fig_mot17(m):
    m = m[m.seq == "COMBINED_SEQ"].set_index("tracker")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    groups = [("HOTA", "HOTA"), ("IDF1", "IDF1"), ("MOTA", "MOTA")]
    x = np.arange(len(groups))
    w = 0.36
    for i, (tr, lab, hatch) in enumerate((("high_only", "只用高信心框", "///"), ("bytetrack", "完整 ByteTrack", None))):
        vals = [m.loc[tr, g] for g, _ in groups]
        bars = axes[0].bar(x + (i - 0.5) * (w + 0.02), vals, w, color=C["official"] if hatch is None else SURF,
                           edgecolor=C["official"], hatch=hatch, linewidth=1.5, label=lab)
        for b, v in zip(bars, vals):
            axes[0].annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                             textcoords="offset points", ha="center", color=INK, fontsize=10)
    axes[0].set_xticks(x, [g[1] for g in groups])
    axes[0].set_ylim(0, 100)
    axes[0].set_title("指標（越高越好）")
    axes[0].grid(axis="x", visible=False)

    groups2 = [("IDSW", "ID 換號"), ("Frag", "軌跡中斷")]
    x2 = np.arange(len(groups2))
    for i, (tr, hatch) in enumerate((("high_only", "///"), ("bytetrack", None))):
        vals = [m.loc[tr, g] for g, _ in groups2]
        bars = axes[1].bar(x2 + (i - 0.5) * (w + 0.02), vals, w, color=C["official"] if hatch is None else SURF,
                           edgecolor=C["official"], hatch=hatch, linewidth=1.5)
        for b, v in zip(bars, vals):
            axes[1].annotate(f"{int(v)}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                             textcoords="offset points", ha="center", color=INK, fontsize=10)
    for j, (g, _) in enumerate(groups2):
        a, b = m.loc["high_only", g], m.loc["bytetrack", g]
        axes[1].annotate(f"−{100 * (1 - b / a):.0f}%", (j, max(a, b)), xytext=(0, 18), textcoords="offset points",
                         ha="center", color=INK, fontsize=10, fontweight="bold")
    axes[1].set_xticks(x2, [g[1] for g in groups2])
    axes[1].set_ylim(0, 900)
    axes[1].set_title("次數（越低越好）")
    axes[1].grid(axis="x", visible=False)
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.text(0.0, -0.04, "資料：MOT17 訓練集後半段（官方 val_half，7 段、2,652 幀）。偵測器：ByteTrack 官方消融權重 YOLOX-X；"
             "評估：TrackEval。", color=INK2, fontsize=9)
    fig.savefig(OUT / "fig3_mot17.png")
    plt.close(fig)


def fig_iou_demo():
    """說明圖：同一顆胡椒粒在相鄰兩幀的框幾乎不重疊。"""
    import cv2
    import sys
    sys.path.insert(0, str(ROOT))
    from src.conveyor.frames import list_frames, load_frame
    seq = ROOT / "data" / "conveyor" / "peppercorns_03"
    paths = list_frames(ROOT / "data" / "zenodo_tablesort" / "peppercorns_03")
    gt = np.loadtxt(seq / "gt.txt", delimiter=",")
    tid, f = 55, 252   # 單獨一顆、位於畫面中段
    r0 = gt[(gt[:, 0] == f) & (gt[:, 1] == tid)][0]
    r1 = gt[(gt[:, 0] == f + 1) & (gt[:, 1] == tid)][0]
    a = load_frame(paths[f - 1]).astype(np.float32)
    b = load_frame(paths[f]).astype(np.float32)
    im = cv2.cvtColor(np.minimum(a, b).astype(np.uint8), cv2.COLOR_BGR2RGB)  # 兩幀疊合（取暗者）
    cx, cy = r0[2] + r0[4] / 2, r0[3] + r0[5] + 20
    x0, y0 = int(cx - 90), int(cy - 110)
    crop = im[y0:y0 + 220, x0:x0 + 180]
    fig, ax = plt.subplots(figsize=(4.2, 5))
    ax.imshow(crop)
    for r, col, ls, lab in ((r0, INK2, "--", "第 t 幀"), (r1, INK, "-", "第 t+1 幀")):
        ax.add_patch(plt.Rectangle((r[2] - x0, r[3] - y0), r[4], r[5], fill=False, ec=col, ls=ls, lw=2.5))
        ax.annotate(lab, (r[2] - x0 + r[4] + 4, r[3] - y0 + r[5] / 2), color=INK, fontsize=10, va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec="none", alpha=0.85))
    iou_w = max(0, min(r0[2] + r0[4], r1[2] + r1[4]) - max(r0[2], r1[2]))
    iou_h = max(0, min(r0[3] + r0[5], r1[3] + r1[5]) - max(r0[3], r1[3]))
    inter = iou_w * iou_h
    iou = inter / (r0[4] * r0[5] + r1[4] * r1[5] - inter)
    ax.set_title(f"相鄰兩幀 IoU = {iou:.2f}", loc="center")
    ax.axis("off")
    fig.text(0.5, 0.02, f"位移 {r1[3] - r0[3]:.0f} px／幀，工件約 {r0[5]:.0f} px", ha="center", color=INK2, fontsize=9)
    fig.savefig(OUT / "fig0_iou_demo.png")
    plt.close(fig)


def fig_votes(skip=4, start=200, window=30):
    """說明圖：時間累積位移投票。4 倍速時位移大於工件間距，最近鄰會配錯，但真實位移的票會集中。"""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.experiments.conveyor_bench import load_mot
    det = load_mot(ROOT / "data" / "conveyor" / "peppercorns_03" / "dets.txt", "det")
    frames = list(range(start, start + skip * (window + 1), skip))
    cen = {f: np.array([((d[0] + d[2]) / 2, (d[1] + d[3]) / 2) for d in det.get(f, []) if d[4] >= 0.5]).reshape(-1, 2)
           for f in frames}
    disp = np.concatenate([(cen[b][None] - cen[a][:, None]).reshape(-1, 2) for a, b in zip(frames[:-1], frames[1:])])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    hb = ax.hexbin(disp[:, 0], disp[:, 1], gridsize=40, cmap="Blues", mincnt=1, linewidths=0.2, edgecolors=SURF,
                   extent=(-1000, 1000, -800, 800))
    cb = fig.colorbar(hb, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("票數", color=INK2)
    cb.outline.set_visible(False)
    peak = hb.get_offsets()[hb.get_array().argmax()]
    ax.annotate(f"輸送帶位移（{peak[0]:.0f}, {peak[1]:.0f}）px：\n每一組相鄰幀都投在這裡", peak, xytext=(60, 220),
                textcoords="data", color=INK, fontsize=10, arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.set_xlabel("水平位移 dx (px)")
    ax.set_ylabel("垂直位移 dy (px)")
    ax.set_title(f"{window} 組相鄰幀、所有框兩兩相減的位移（{skip} 倍速）")
    ax.grid(False)
    fig.text(0.0, -0.02, "錯誤配對的位移每次都不同、分散在各處；真實位移每一幀都相同，票數持續累積。",
             color=INK2, fontsize=9)
    fig.savefig(OUT / "fig5_votes.png")
    plt.close(fig)


def fig_shape_demo(gt_id=11, frame=31):
    """說明圖：圓柱進入畫面時框被裁切，Kalman 對形狀平滑太慢，輸出的框太寬。"""
    import cv2
    import sys
    sys.path.insert(0, str(ROOT))
    from src.conveyor.frames import list_frames, load_frame
    from src.experiments.conveyor_bench import load_mot
    from src.tracker import BYTETracker, TrackerConfig
    seq = ROOT / "data" / "conveyor" / "cylinders_06"
    det = load_mot(seq / "dets.txt", "det")
    gt = np.loadtxt(seq / "gt.txt", delimiter=",")
    g = gt[(gt[:, 0] == frame) & (gt[:, 1] == gt_id)][0]
    gb = np.array([g[2], g[3], g[2] + g[4], g[3] + g[5]])
    outs = {}
    for snap in (False, True):
        trk = BYTETracker(TrackerConfig(frame_rate=192.9, belt_prior=True, assoc="center", shape_from_det=snap))
        for f in range(1, frame + 1):
            o = trk.update(np.array(det.get(f, []), dtype=float).reshape(-1, 5))
        c = np.array([(t.tlbr[0] + t.tlbr[2]) / 2 for t in o]), np.array([(t.tlbr[1] + t.tlbr[3]) / 2 for t in o])
        k = np.argmin(np.hypot(c[0] - (gb[0] + gb[2]) / 2, c[1] - (gb[1] + gb[3]) / 2))
        outs[snap] = o[k].tlbr
    im = cv2.cvtColor(load_frame(list_frames(ROOT / "data" / "zenodo_tablesort" / "cylinders_06")[frame - 1]), cv2.COLOR_BGR2RGB)
    cx, cy = (gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2
    x0, y0 = int(cx - 80), int(cy - 70)
    crop = im[y0:y0 + 140, x0:x0 + 160]

    def iou(a, b):
        w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, snap, title in ((axes[0], False, "修正前：形狀也用 Kalman 平滑"), (axes[1], True, "修正後：形狀採用偵測值")):
        ax.imshow(crop)
        b = outs[snap]
        ax.add_patch(plt.Rectangle((gb[0] - x0, gb[1] - y0), gb[2] - gb[0], gb[3] - gb[1], fill=False, ec=INK, lw=2, ls="--"))
        ax.add_patch(plt.Rectangle((b[0] - x0, b[1] - y0), b[2] - b[0], b[3] - b[1], fill=False, ec=C["improved"], lw=2.5))
        ax.set_title(title, loc="left", fontsize=11)
        ax.text(0.5, -0.06, f"輸出框與標準答案 IoU = {iou(b, gb):.2f}", transform=ax.transAxes, ha="center", va="top",
                color=INK, fontsize=10)
        ax.axis("off")
    fig.text(0.5, -0.06, "虛線＝標準答案，藍框＝追蹤器輸出。圓柱進入畫面時只露出一小截（框是橫的），完全進入後是直的。",
             ha="center", color=INK2, fontsize=9)
    fig.savefig(OUT / "fig6_shape_demo.png")
    plt.close(fig)


def fig_owl():
    """開放詞彙偵測（OWLv2 零樣本）＋改良版追蹤：計數誤差 vs 速度，和自訓 YOLO11s 比較；
    右圖拆解胡椒粒的計數：多數（重複軌跡、誤判）往上、漏數往下。"""
    import json
    C_OWL = "#ee7fac"
    det_style = {"YOLO11s": dict(color=C["improved"], marker="o", label="自訓 YOLO11s（需標註＋訓練）"),
                 "OWLv2": dict(color=C_OWL, marker="s", label="OWLv2 零樣本（只給文字提示）")}
    paths = {"peppercorns_03": {"YOLO11s": "results/peppercorns_03_yolo", "OWLv2": "results/owl/peppercorns_03"},
             "cylinders_06": {"YOLO11s": "results/cylinders_06_yolo", "OWLv2": "results/owl/cylinders_06"}}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, (seq, title, unit) in zip(axes[:2], (("peppercorns_03", "胡椒粒：計數誤差", "顆"),
                                                 ("cylinders_06", "圓柱：計數誤差", "個"))):
        n_gt = None
        for det, p in paths[seq].items():
            d = pd.read_csv(ROOT / p / "bench.csv")
            s = d[(d.band == 0) & (d["drop"] == 0) & (d.tracker == "+belt+center")].sort_values("speed_x")
            n_gt = int(s.count_gt.iloc[0])
            st = det_style[det]
            ax.plot(s.speed_x, s.count_err_pct, color=st["color"], marker=st["marker"], lw=2, ms=6,
                    markeredgecolor=SURF, markeredgewidth=1.5, label=st["label"])
        ax.set_title(f"{title}（{n_gt} {unit}）")
        ax.set_xlabel("偵測間隔／輸送帶速度（×倍）")
        ax.set_ylabel("計數誤差 (%)")
        ax.set_xticks([1, 2, 3, 4, 6, 8])
        ax.set_ylim(0, 15)
    # 右：胡椒粒 OWLv2 的計數組成
    oc = json.loads((ROOT / "results/owl/overcount_peppercorns_03_dets_owlv2.json").read_text(encoding="utf-8"))
    ks = sorted(int(k) for k in oc)
    dup = np.array([oc[str(k)].get("重複", 0) for k in ks])
    fp = np.array([oc[str(k)].get("誤判", 0) for k in ks])
    miss = np.array([92 - oc[str(k)].get("正確", 0) for k in ks])
    ax = axes[2]
    x = np.arange(len(ks))
    ax.bar(x, dup, 0.55, color=C_OWL, label="重複（同一顆被追成兩條軌跡）")
    ax.bar(x, fp, 0.55, bottom=dup, color=SURF, edgecolor=C_OWL, hatch="///", linewidth=1.2, label="誤判（不是工件）")
    ax.bar(x, -miss, 0.55, color="#b5b5b5", label="漏數")
    for i in range(len(ks)):
        net = dup[i] + fp[i] - miss[i]
        ax.annotate(f"淨 {net:+d}", (x[i], dup[i] + fp[i]), xytext=(0, 4), textcoords="offset points",
                    ha="center", color=INK, fontsize=10)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [f"{k}×" for k in ks])
    ax.set_ylim(-16, 12)
    ax.set_ylabel("顆數（往上：多數，往下：漏數）")
    ax.set_title("胡椒粒 OWLv2：計數誤差的組成")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.36, 1.07))
    fig.text(0.0, -0.05, "追蹤器皆為改良版（速度先驗＋中心距離＋形狀採偵測值）。只評估測試段（每段錄影後半部），無遮擋。"
             "OWLv2 分數以前半段最佳 F1 門檻校正到 0.6。偵測間隔 k ＝ 每 k 幀偵測一次（等同輸送帶加速 k 倍）。",
             color=INK2, fontsize=9)
    fig.savefig(OUT / "fig7_owl.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "results" / "peppercorns_03" / "bench.csv")
    fig_speed(df)
    cyl = ROOT / "results" / "cylinders_06" / "bench.csv"
    if cyl.exists():
        fig_speed(pd.read_csv(cyl), "fig4_speed_cylinders.png", "個", "Zenodo Tablesort 圓柱錄影第 6 段")
    fig_drop(df)
    fig_mot17(pd.read_csv(ROOT / "results" / "mot17" / "mot17_val.csv"))
    fig_iou_demo()
    fig_votes()
    fig_shape_demo()
    if (ROOT / "results/owl/overcount_peppercorns_03_dets_owlv2.json").exists():
        fig_owl()
    print("saved to", OUT)


if __name__ == "__main__":
    main()
