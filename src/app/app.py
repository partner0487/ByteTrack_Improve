"""產線多物件追蹤監控系統 — Gradio 介面。

執行：python -m src.app.app    （瀏覽器開 http://127.0.0.1:7860）

選一個範例場景，偵測器與計數方式由場景決定：
- 輸送帶（Zenodo Tablesort）：自訓 YOLO11s，越線計數＋待確認＋接觸／滯留警示
- 網路輸送帶影片（行李箱、雞蛋，Mixkit）：OWLv2 文字提示（零樣本，沒訓練過），越線計數
- 螺絲掉落（期中專題影片）：OWLv2 文字提示（零樣本），統計畫面上的物件數與類別
- 行人（MOT17）：YOLO11s COCO，越線人次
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

from src.app.pipeline import (MM_PER_PX, Monitor, MonitorConfig, OwlPipelineDetector, PerFrameCounter, VideoWriter,
                              YoloDetector, iter_tablesort, iter_video, parse_prompts)
from src.tracker import TrackerConfig

ROOT = Path(__file__).resolve().parents[2]
TABLESORT = ROOT / "data" / "zenodo_tablesort"
SAMPLES = ROOT / "data" / "samples"
WEIGHTS = ROOT / "weights" / "conveyor_yolo11s.pt"
NATIVE_FPS = 192.9
IMPROVED = dict(belt_prior=True, assoc="center", shape_from_det=True)
TRACKERS = {"改良版（輸送帶速度先驗＋中心距離）": IMPROVED, "原版 ByteTrack": {}}
SCREW_PROMPT = "screw|a small metal screw with threads|a cam lock nut"   # 期中 Demo 的提示（OWLv2 分不出偏心輪，合成一類）
SCREW_RAW_THR = 0.2          # OWLv2 原始分數門檻（對應 ByteTrack 新軌跡門檻 0.6）

_ALL = {
    "輸送帶・胡椒粒": dict(kind="conveyor", src=TABLESORT / "peppercorns_03"),
    "輸送帶・圓柱": dict(kind="conveyor", src=TABLESORT / "cylinders_06"),
    "輸送帶・行李箱（OWLv2 零樣本）": dict(kind="belt", src=SAMPLES / "luggage_belt.mp4", prompt="suitcase|a piece of luggage",
                                     line=0.6, axis="h", dir=1, raw_thr=0.3,
                                     roi=[(0.44, 0), (0.65, 0), (0.65, 1), (0.44, 1)]),   # 只看輸送帶
    "輸送帶・雞蛋（OWLv2 零樣本）": dict(kind="belt", src=SAMPLES / "eggs_belt.mp4", prompt="egg|a white egg",
                                   line=0.5, axis="v", dir=-1,
                                   roi=[(0, 0.86), (0.25, 0.74), (1, 0.10), (1, 0.30), (0, 1)]),   # 沿輸送帶的斜帶狀範圍
    "螺絲掉落（期中專題影片）": dict(kind="scene", src=SAMPLES / "screws_falling.mp4", prompt=SCREW_PROMPT),
    "行人・街道（MOT17-02）": dict(kind="people", src=SAMPLES / "MOT17-02_people.mp4", line=0.5, axis="v"),
    "行人・廣場俯視（MOT17-04）": dict(kind="people", src=SAMPLES / "MOT17-04_people.mp4", line=0.5, axis="h"),
    "行人・商店門口（MOT17-09）": dict(kind="people", src=SAMPLES / "MOT17-09_people.mp4", line=0.5, axis="v"),
}
SCENES = {k: v for k, v in _ALL.items() if v["src"].exists()}
DEFAULT = next(iter(SCENES))
COMPARE_NOTE = {
    "conveyor": "**原版 ByteTrack vs 改良版**：同一段錄影、同一個偵測器，只換追蹤器。速度倍率調高，差距更明顯。",
    "belt": "**原版 ByteTrack vs 改良版**：網路上的輸送帶影片，偵測器是 OWLv2（只給文字提示，沒有訓練）。"
            "行李箱和雞蛋比自己的大小移動得慢，前後幀的框一直重疊，所以速度倍率調到 8 倍兩者都還數對；"
            "原版要到每幀移動接近物件大小時才會失效（見胡椒粒）。這裡要看的是：改良版在一般情況下不會變差。",
    "scene": "**期中 vs 期末**：同一段期中影片、同一個 OWLv2 偵測器。左邊是期中做法（每幀各自偵測、各自計數），"
             "右邊加上改良版追蹤（同一個物件保持同一個 ID，類別由整條軌跡投票）。",
    "people": "**只用高信心框 vs 完整 ByteTrack**（題目指定的比較）：同一段行人影片、同一個偵測器，"
              "右邊多了用低信心框（遮擋、模糊時）接回軌跡的第二階段。",
}
_cache: dict = {}


def to_h264(src: Path) -> str:
    import imageio_ffmpeg
    out = Path(tempfile.mkdtemp()) / "out.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(src),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", str(out)], check=True)
    return str(out)


def detector_for(kind, prompt, raw_thr=SCREW_RAW_THR):
    if kind == "conveyor":
        if "yolo" not in _cache:
            _cache["yolo"] = YoloDetector(WEIGHTS)
        return _cache["yolo"]
    if kind == "people":
        if "coco" not in _cache:
            _cache["coco"] = YoloDetector("yolo11s.pt", conf=0.1, imgsz=1280, classes=[0])
        return _cache["coco"]
    if "owl" not in _cache:
        _cache["owl"] = OwlPipelineDetector()
    if not parse_prompts(prompt or ""):
        raise gr.Error("請輸入至少一個文字提示（英文）")
    _cache["owl"].configure(prompt, raw_thr, max_area_frac=0.25, contain_frac=0.7 if kind == "belt" else None)
    return _cache["owl"]


def frames_for(scene, speed, max_frames):
    """回傳 (影格迭代器, fps, 幀數上限)。"""
    sc = SCENES[scene]
    if sc["kind"] == "conveyor":
        return iter_tablesort(sc["src"], step=speed, max_frames=max_frames), NATIVE_FPS / speed, max_frames
    cap = cv2.VideoCapture(str(sc["src"]))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    k = speed if sc["kind"] == "belt" else 1
    frames = (fr for i, fr in enumerate(iter_video(sc["src"])) if i % k == 0)
    frames = (fr for _, fr in zip(range(max_frames), frames))
    return frames, fps / k, min((n + k - 1) // k, max_frames)


def make_cfg(scene, fps, tracker_opts):
    sc = SCENES[scene]
    belt = sc["kind"] == "belt"
    return MonitorConfig(line_y_frac=sc.get("line", 0.75), line_axis=sc.get("axis", "h"), line_dir=sc.get("dir", 1),
                         fps=fps, mode="conveyor" if belt else sc["kind"], mm_per_px=None if belt else MM_PER_PX,
                         roi=sc.get("roi"),
                         **(dict(touch_gap_px=-1e9, stall_frames=10 ** 9) if belt else {}),   # 網路影片：不發接觸／滯留警示
                         tracker=TrackerConfig(frame_rate=fps, **tracker_opts))


def run_sides(scene, sides, speed=1, max_frames=400, prompt="", progress=None):
    """讀一次影格、偵測一次，同時餵給每一邊（追蹤器或期中的逐幀計數），各自輸出標註影片。"""
    kind = SCENES[scene]["kind"]
    det = detector_for(kind, prompt, SCENES[scene].get("raw_thr", SCREW_RAW_THR))
    frames, fps, total = frames_for(scene, int(speed), int(max_frames))
    classes = list(getattr(det, "class_names", []) or []) if kind == "scene" else []
    workers = [PerFrameCounter(classes) if s == "perframe" else Monitor(make_cfg(scene, fps, s), classes) for s in sides]
    writers = []
    for i, fr in enumerate(frames, start=1):
        if not writers:
            writers = [VideoWriter(Path(tempfile.mkdtemp()) / "raw.mp4", 30, (fr.shape[1], fr.shape[0])) for _ in sides]
        dets = det(fr)
        for w, wr in zip(workers, writers):
            wr(w.step(fr, dets))
        if progress is not None:
            progress(min(i / max(total, 1), 1.0), desc=f"處理第 {i} 幀")
    for wr in writers:
        wr.close()
    return [to_h264(wr.path) for wr in writers], workers, fps


def _jitter(series):
    s = np.asarray(series[len(series) // 2:], dtype=float)       # 後半段（螺絲已落定）
    return (float(s.mean()), float(np.abs(np.diff(s)).mean())) if len(s) > 1 else (0.0, 0.0)


def stats_md(scene, w, fps):
    kind = SCENES[scene]["kind"]
    if isinstance(w, PerFrameCounter):
        mean, jit = _jitter([r["n"] for r in w.per_frame])
        last = w.per_frame[-1]
        return (f"### 最後一幀偵測到 **{last['n']}** 個\n"
                f"- 後半段每幀數量：平均 {mean:.1f} 個，**相鄰兩幀平均差 {jit:.2f} 個**（偵測忽有忽無，數字跟著跳）\n"
                f"- 沒有 ID：無法知道前後幀是不是同一個物件")
    res = w.finish()
    secs = res.frames / fps
    if kind == "scene":
        mean, jit = _jitter([r["n_tracks"] for r in res.per_frame])
        last = res.per_frame[-1]
        by = "（" + "、".join(f"{c} **{last['by_class'].get(c, 0)}**" for c in res.classes) + "）" \
            if len(res.classes) > 1 else ""
        return (f"### 最後一幀追蹤中 **{last['n_tracks']}** 個{by}\n"
                f"- 後半段每幀數量：平均 {mean:.1f} 個，**相鄰兩幀平均差 {jit:.2f} 個**\n"
                f"- 每個物件有固定 ID" + ("，類別由整條軌跡投票決定" if by else "（偵測忽略一兩幀也不會消失）"))
    n, unc = len(res.events), sum(e.uncertain for e in res.events)
    ids = len({t[0] for r in res.per_frame for t in r["tracks"]})
    if kind == "people":
        return (f"### 越線人次 **{n}**　（待確認 {unc}）\n"
                f"- 影片長度 {secs:.1f} 秒（{res.frames} 幀）→ **{60 * n / max(secs, 1e-6):.0f} 人次/分**\n"
                f"- 共出現 {ids} 個追蹤 ID")
    alerts = Counter(a["type"] for a in res.alerts)
    if kind == "belt":
        return (f"### 計數 **{n}** 個　（待確認 {unc}）\n"
                f"- 影片長度 {secs:.1f} 秒（{res.frames} 幀）→ 產量 **{60 * n / max(secs, 1e-6):.0f} 個/分**\n"
                "- 偵測器：OWLv2，只給文字提示，沒有用這段影片訓練或標註")
    bs = [r["belt_mm_s"] for r in res.per_frame if r["belt_mm_s"] > 0]
    belt = float(np.median(bs)) / 1000 if bs else 0
    return (f"### 計數 **{n}** 顆　（待確認 {unc}）\n"
            f"- 影片長度 {secs:.2f} 秒（{res.frames} 幀，{fps:.1f} fps）→ 產量 **{n / max(secs, 1e-6):.1f} 顆/秒**\n"
            + (f"- 估計輸送帶速度 **{belt:.2f} m/s**（每像素 {MM_PER_PX} mm）\n" if belt > 0 else "- 輸送帶速度：無法估計\n")
            + "- 警示：" + ("、".join(f"{k} {v} 次" for k, v in alerts.items()) if alerts else "無"))


def monitor(scene, tracker_name, speed, prompt, progress=gr.Progress()):
    kind = SCENES[scene]["kind"]
    opts = {} if kind == "people" else TRACKERS[tracker_name]   # 行人沒有共同運動方向，用原版設定
    (video,), (w,), fps = run_sides(scene, [opts], speed, 600 if kind == "belt" else 400, prompt, progress)
    res = w.finish()
    key = "n_tracks" if kind == "scene" else "count"
    curve = pd.DataFrame([{"時間(秒)": r["frame"] / fps, "數量": r[key]} for r in res.per_frame])
    ev = pd.DataFrame([{"幀": e.frame, "時間(秒)": round(e.frame / fps, 2), "ID": e.track_id,
                        "狀態": "待確認" if e.uncertain else "確定", "原因": "、".join(e.flags)} for e in res.events])
    al = pd.DataFrame([{"幀": a["frame"], "時間(秒)": round(a["frame"] / fps, 2), "類型": a["type"],
                        "ID": ", ".join(map(str, a["ids"]))} for a in res.alerts])
    return (video, stats_md(scene, w, fps),
            gr.update(value=curve, label="畫面上追蹤中的數量" if kind == "scene" else "累計數量"),
            gr.update(value=ev, visible=kind != "scene"), gr.update(value=al, visible=kind == "conveyor"))


def compare(scene, speed, prompt, progress=gr.Progress()):
    kind = SCENES[scene]["kind"]
    sides, names = {
        "conveyor": ([{}, IMPROVED], ["原版 ByteTrack", "改良版（輸送帶速度先驗＋中心距離）"]),
        "belt": ([{}, IMPROVED], ["原版 ByteTrack（OWLv2 偵測）", "改良版（OWLv2 偵測）"]),
        "scene": (["perframe", IMPROVED], ["期中做法：每幀各自偵測、計數（不追蹤）", "期末：OWLv2＋改良版追蹤"]),
        "people": ([dict(high_only=True), {}], ["只用高信心框", "完整 ByteTrack（高＋低信心框）"]),
    }[kind]
    videos, workers, fps = run_sides(scene, sides, speed if kind in ("conveyor", "belt") else 1,
                                     600 if kind == "belt" else 300, prompt, progress)
    return [gr.update(value=videos[0], label=names[0]), stats_md(scene, workers[0], fps),
            gr.update(value=videos[1], label=names[1]), stats_md(scene, workers[1], fps)]


def scene_controls(scene):
    sc = SCENES[scene]
    kind = sc["kind"]
    return (gr.update(visible=kind != "people"), gr.update(visible=kind in ("conveyor", "belt")),
            gr.update(visible=kind in ("scene", "belt"), value=sc.get("prompt", "")))


def _fig(path, title, scale=1):
    # 標題放在圖上方的 Markdown，避免 Gradio 的浮動標籤蓋住圖裡的標題與圖例
    with gr.Column(scale=scale):
        gr.Markdown(f"**{title}**")
        gr.Image(str(path), show_label=False)


with gr.Blocks(title="產線多物件追蹤監控系統") as demo:
    gr.Markdown("# 產線多物件追蹤監控系統\n以 ByteTrack 為基礎、針對輸送帶改良的多物件追蹤與計數。範例影片："
                "Zenodo Tablesort 輸送帶錄影（CC BY 4.0）、Mixkit 的行李箱與雞蛋輸送帶影片、期中專題的螺絲掉落影片（Mixkit）、"
                "MOT17 行人。")
    with gr.Tab("監控"):
        with gr.Row():
            with gr.Column(scale=1):
                scene = gr.Dropdown(list(SCENES), value=DEFAULT, label="範例場景")
                tracker = gr.Radio(list(TRACKERS), value=list(TRACKERS)[0], label="追蹤器")
                speed = gr.Slider(1, 8, value=1, step=1, label="輸送帶速度倍率（每 k 幀取一幀）")
                prompt = gr.Textbox(SCREW_PROMPT, label="文字提示（OWLv2，英文；逗號分隔類別、| 分隔同義描述）",
                                    visible=False)
                run = gr.Button("開始", variant="primary")
            with gr.Column(scale=2):
                video = gr.Video(label="追蹤結果（綠＝已計數、橘＝待確認、紅＝接觸／滯留、藍＝追蹤中）")
                stats = gr.Markdown()
                curve = gr.LinePlot(x="時間(秒)", y="數量", label="累計數量")
        with gr.Row():
            events = gr.Dataframe(label="計數事件")
            alerts = gr.Dataframe(label="異常警示")
        scene.change(scene_controls, scene, [tracker, speed, prompt])
        run.click(monitor, [scene, tracker, speed, prompt], [video, stats, curve, events, alerts])
    with gr.Tab("比較"):
        note = gr.Markdown(COMPARE_NOTE[SCENES[DEFAULT]["kind"]])
        with gr.Row():
            c_scene = gr.Dropdown(list(SCENES), value=DEFAULT, label="範例場景")
            c_speed = gr.Slider(1, 8, value=2, step=1, label="輸送帶速度倍率")
            c_prompt = gr.Textbox(SCREW_PROMPT, label="文字提示（OWLv2）", visible=False)
            c_run = gr.Button("比較", variant="primary")
        with gr.Row():
            with gr.Column():
                v1 = gr.Video(label="左")
                s1 = gr.Markdown()
            with gr.Column():
                v2 = gr.Video(label="右")
                s2 = gr.Markdown()
        c_scene.change(lambda s: (COMPARE_NOTE[SCENES[s]["kind"]], *scene_controls(s)[1:]), c_scene,
                       [note, c_speed, c_prompt])
        c_run.click(compare, [c_scene, c_speed, c_prompt], [v1, s1, v2, s2])
    with gr.Tab("實驗結果"):
        figs = ROOT / "figures"
        with gr.Row():
            _fig(figs / "fig0_iou_demo.png", "問題：相鄰兩幀幾乎不重疊", 1)
            _fig(figs / "fig1_speed.png", "不同輸送帶速度下的計數誤差與 HOTA（胡椒粒）", 3)
        with gr.Row():
            _fig(figs / "fig7_owl.png", "開放詞彙偵測（OWLv2 零樣本，延續期中專題）＋改良版追蹤")
        with gr.Row():
            _fig(figs / "fig3_mot17.png", "MOT17：只用高信心框 vs 完整 ByteTrack")

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=False,
                        allowed_paths=[str(ROOT / "figures")])
