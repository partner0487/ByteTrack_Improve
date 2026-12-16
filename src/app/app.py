"""產線多物件追蹤監控系統 — Gradio 介面。

執行：python -m src.app.app    （瀏覽器開 http://127.0.0.1:7860）
"""
from __future__ import annotations

import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

import json

from src.app.pipeline import (MM_PER_PX, MonitorConfig, OwlPipelineDetector, ThresholdDetector, VideoWriter,
                              YoloDetector, iter_tablesort, iter_video, run_monitor)
from src.conveyor.frames import list_frames, load_frame
from src.tracker import TrackerConfig

ROOT = Path(__file__).resolve().parents[2]
TABLESORT = ROOT / "data" / "zenodo_tablesort"
WEIGHTS = ROOT / "weights" / "conveyor_yolo11s.pt"
NATIVE_FPS = 192.9

SAMPLES = {p.name: p for p in sorted(TABLESORT.iterdir()) if p.is_dir()} if TABLESORT.exists() else {}
DEFAULT_SAMPLE = "peppercorns_03" if "peppercorns_03" in SAMPLES else next(iter(SAMPLES), None)
TRACKERS = {
    "改良版（輸送帶速度先驗＋中心距離）": dict(belt_prior=True, assoc="center", shape_from_det=True),
    "原版 ByteTrack": dict(),
    "改良版・只用高信心框": dict(belt_prior=True, assoc="center", shape_from_det=True, high_only=True),
}
DETECTORS = ["自訓 YOLO11s（工件）", "OWLv2 開放詞彙（文字提示，零樣本）", "門檻切割（傳統影像處理）",
             "YOLO11s COCO（行人：作業區人流）"]
# 開放詞彙：預設提示（期中 Owl_Sam 格式：逗號分隔類別、'|' 分隔同義描述）
DEFAULT_PROMPTS = {
    "peppercorns_03": "a peppercorn|a photo of a peppercorn|a small round seed",
    "cylinders_06": "a green cylinder|a small green plastic cylinder|a cylinder",
}


def owl_defaults(sample):
    """預設提示與原始分數門檻（有校正檔就用前半段最佳 F1 門檻）。"""
    prompt = DEFAULT_PROMPTS.get(sample, "a small object")
    calib = ROOT / "data" / "conveyor" / str(sample) / "owlv2_calib.json"
    thr = json.loads(calib.read_text(encoding="utf-8"))["best_f1_threshold"] if calib.exists() else 0.03
    return prompt, round(float(thr), 3)

_cache: dict = {}


def to_h264(src: Path) -> str:
    import imageio_ffmpeg
    out = Path(tempfile.mkdtemp()) / "out.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(src),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", str(out)], check=True)
    return str(out)


def get_detector(name, sample_frames, prompt="", owl_thr=0.03):
    if name.startswith("OWLv2"):
        if "owl" not in _cache:
            _cache["owl"] = OwlPipelineDetector()
        _cache["owl"].configure(prompt, owl_thr)
        return _cache["owl"]
    if name.startswith("自訓"):
        if "yolo" not in _cache:
            _cache["yolo"] = YoloDetector(WEIGHTS)
        return _cache["yolo"]
    if name.startswith("YOLO11s COCO"):
        if "coco" not in _cache:
            _cache["coco"] = YoloDetector("yolo11s.pt", conf=0.1, imgsz=1280, classes=[0])
        return _cache["coco"]
    return ThresholdDetector(sample_frames)


def source_frames(sample, upload, speed, max_frames):
    """回傳 (影格迭代器工廠, 實際 fps, 用來建背景的影格)。"""
    if upload:
        cap = cv2.VideoCapture(upload)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()
        bg = [f for i, f in enumerate(iter_video(upload, 300)) if i % 10 == 0]
        return (lambda: (f for i, f in enumerate(iter_video(upload)) if i % speed == 0 and i // speed < max_frames)), \
            fps / speed, bg
    folder = SAMPLES[sample]
    paths = list_frames(folder)
    bg = [load_frame(paths[i]) for i in range(0, len(paths), max(1, len(paths) // 40))]
    return (lambda: iter_tablesort(folder, step=speed, max_frames=max_frames)), NATIVE_FPS / speed, bg


def monitor(sample, upload, detector_name, tracker_name, speed, line_frac, max_frames, prompt="", owl_thr=0.03,
            progress=gr.Progress()):
    speed, max_frames = int(speed), int(max_frames)
    make_iter, fps, bg = source_frames(sample, upload, speed, max_frames)
    try:
        det = get_detector(detector_name, bg, prompt, owl_thr)
    except ValueError as e:
        raise gr.Error(str(e))
    opts = dict(TRACKERS[tracker_name])
    people = detector_name.startswith("YOLO11s COCO")
    if people:
        opts = {}  # 行人沒有共同運動方向，用原版設定
    cfg = MonitorConfig(line_y_frac=line_frac, fps=fps, tracker=TrackerConfig(frame_rate=fps, **opts),
                        mode="people" if people else "conveyor")
    first = next(make_iter())
    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    w = VideoWriter(tmp, 30, (first.shape[1], first.shape[0]))
    res = run_monitor(make_iter(), det, cfg, writer=w,
                      progress=lambda f: progress(min(f / max_frames, 1.0), desc=f"處理第 {f} 幀"))
    w.close()
    video = to_h264(tmp)

    n = len(res.events)
    unc = [e for e in res.events if e.uncertain]
    secs = res.frames / fps
    bs = [r["belt_mm_s"] for r in res.per_frame if r["belt_mm_s"] > 0]
    belt = float(np.median(bs)) / 1000 if bs else 0   # 整段中位數（單幀估計在畫面工件少時較不穩）
    alerts = Counter(a["type"] for a in res.alerts)
    if people:
        stats = (f"### 越線人次 **{n}**　（待確認 {len(unc)}）\n"
                 f"- 影片長度 {secs:.2f} 秒（{res.frames} 幀，{fps:.1f} fps）→ **{60 * n / max(secs, 1e-6):.0f} 人次/分**\n"
                 f"- 行人模式：雙向越線計數，使用原版 ByteTrack 設定")
    else:
        stats = (f"### 計數 **{n}** 顆　（待確認 {len(unc)}）\n"
                 f"- 影片長度 {secs:.2f} 秒（{res.frames} 幀，{fps:.1f} fps）→ 產量 **{n / max(secs, 1e-6):.1f} 顆/秒**\n"
                 + (f"- 估計輸送帶速度 **{belt:.2f} m/s**（每像素 {MM_PER_PX} mm，僅適用 Tablesort 錄影）\n" if belt > 0 else "")
                 + "- 警示：" + ("、".join(f"{k} {v} 次" for k, v in alerts.items()) if alerts else "無"))
        if len(res.classes) > 1:
            by = Counter(e.label for e in res.events)
            stats += "\n- 各類別（整條軌跡投票）：" + "、".join(f"{c} **{by.get(c, 0)}**" for c in res.classes)
    ev = pd.DataFrame([{"幀": e.frame, "時間(秒)": round(e.frame / fps, 3), "工件 ID": e.track_id,
                        **({"類別": e.label} if len(res.classes) > 1 else {}),
                        "狀態": "待確認" if e.uncertain else "確定", "原因": "、".join(e.flags)} for e in res.events])
    al = pd.DataFrame([{"幀": a["frame"], "時間(秒)": round(a["frame"] / fps, 3), "類型": a["type"],
                        "工件 ID": ", ".join(map(str, a["ids"]))} for a in res.alerts])
    curve = pd.DataFrame([{"時間(秒)": r["frame"] / fps, "累計數量": r["count"]} for r in res.per_frame])
    return video, stats, ev, al, curve


def compare(sample, speed, max_frames, progress=gr.Progress()):
    outs = []
    for name in ("原版 ByteTrack", "改良版（輸送帶速度先驗＋中心距離）"):
        v, s, *_ = monitor(sample, None, DETECTORS[0], name, speed, 0.75, max_frames, progress=progress)
        outs += [v, f"**{name}**\n\n" + s]
    return outs


def _fig(path, title, scale=1):
    # 標題放在圖上方的 Markdown，避免 Gradio 的浮動標籤蓋住圖裡的標題與圖例
    with gr.Column(scale=scale):
        gr.Markdown(f"**{title}**")
        gr.Image(str(path), show_label=False)


def results_tab():
    figs = ROOT / "figures"
    with gr.Row():
        _fig(figs / "fig0_iou_demo.png", "問題：相鄰兩幀幾乎不重疊", 1)
        _fig(figs / "fig1_speed.png", "不同輸送帶速度下的計數誤差與 HOTA", 3)
    with gr.Row():
        _fig(figs / "fig6_shape_demo.png", "換成圓柱才發現的問題：框的形狀落後", 2)
        _fig(figs / "fig4_speed_cylinders.png", "圓柱：不同輸送帶速度下的計數誤差與 HOTA", 3)
    with gr.Row():
        _fig(figs / "fig7_owl.png", "開放詞彙偵測（OWLv2 零樣本，延續期中專題）＋改良版追蹤")
    with gr.Row():
        _fig(figs / "fig2_low_score.png", "低信心框接回的效果（輸送帶）")
        _fig(figs / "fig3_mot17.png", "MOT17：只用高信心框 vs 完整 ByteTrack")
    mot = ROOT / "results" / "mot17" / "mot17_val.csv"
    if mot.exists():
        df = pd.read_csv(mot)
        gr.Dataframe(df.round(1), label="MOT17 val_half 各序列結果")


with gr.Blocks(title="產線多物件追蹤監控系統") as demo:
    gr.Markdown("# 產線多物件追蹤監控系統\n以 ByteTrack 為基礎、針對輸送帶改良的工件追蹤、計數與異常監控。"
                "範例影片：Zenodo Tablesort 光學分選機錄影（192.9 fps，CC BY 4.0）。")
    with gr.Tab("產線監控"):
        with gr.Row():
            with gr.Column(scale=1):
                sample = gr.Dropdown(list(SAMPLES), value=DEFAULT_SAMPLE, label="範例錄影")
                upload = gr.Video(label="或上傳影片（mp4）", sources=["upload"])
                detector = gr.Radio(DETECTORS, value=DETECTORS[0], label="偵測器")
                _p0, _t0 = owl_defaults(DEFAULT_SAMPLE)
                with gr.Group(visible=False) as owl_box:
                    prompt = gr.Textbox(_p0, label="文字提示（OWLv2；逗號分隔類別，| 分隔同義描述，只支援英文）",
                                        info="例：a peppercorn|a small round seed, a green cylinder")
                    owl_thr = gr.Slider(0.005, 0.15, value=_t0, step=0.001, label="OWLv2 偵測門檻（原始分數）",
                                        info="預設為前半段錄影的最佳 F1 門檻；這個分數會對應到 ByteTrack 的新軌跡門檻 0.6")
                tracker = gr.Radio(list(TRACKERS), value=list(TRACKERS)[0], label="追蹤器")
                speed = gr.Slider(1, 8, value=1, step=1, label="輸送帶速度倍率／偵測間隔（每 k 幀處理一幀）")
                line = gr.Slider(0.3, 0.9, value=0.75, step=0.05, label="計數線位置（畫面高度比例）")
                maxf = gr.Slider(50, 800, value=400, step=50, label="最多處理幀數")
                run = gr.Button("開始監控", variant="primary")
            with gr.Column(scale=2):
                video = gr.Video(label="追蹤結果（綠＝已計數、橘＝待確認、紅＝接觸／滯留、藍＝追蹤中）")
                stats = gr.Markdown()
                curve = gr.LinePlot(x="時間(秒)", y="累計數量", label="累計數量")
        with gr.Row():
            events = gr.Dataframe(label="計數事件")
            alerts = gr.Dataframe(label="異常警示")
        detector.change(lambda d: gr.update(visible=d.startswith("OWLv2")), detector, owl_box)
        sample.change(lambda s: list(owl_defaults(s)), sample, [prompt, owl_thr])
        run.click(monitor, [sample, upload, detector, tracker, speed, line, maxf, prompt, owl_thr],
                  [video, stats, events, alerts, curve])
    with gr.Tab("原版 vs 改良版"):
        gr.Markdown("同一段錄影、同一個偵測器，只換追蹤器。把速度倍率調高，差距會更明顯。")
        with gr.Row():
            c_sample = gr.Dropdown(list(SAMPLES), value=DEFAULT_SAMPLE, label="範例錄影")
            c_speed = gr.Slider(1, 8, value=2, step=1, label="輸送帶速度倍率")
            c_max = gr.Slider(50, 800, value=300, step=50, label="最多處理幀數")
            c_run = gr.Button("比較", variant="primary")
        with gr.Row():
            with gr.Column():
                v1 = gr.Video(label="原版 ByteTrack")
                s1 = gr.Markdown()
            with gr.Column():
                v2 = gr.Video(label="改良版")
                s2 = gr.Markdown()
        c_run.click(compare, [c_sample, c_speed, c_max], [v1, s1, v2, s2])
    with gr.Tab("實驗結果"):
        results_tab()
    with gr.Tab("系統說明"):
        gr.Markdown((ROOT / "src" / "app" / "ABOUT.md").read_text(encoding="utf-8")
                    if (ROOT / "src" / "app" / "ABOUT.md").exists() else "")

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=False,
                        allowed_paths=[str(ROOT / "figures")])
