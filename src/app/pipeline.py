"""產線監控核心流程：影格 → 偵測 → 追蹤 → 越線計數（含「待確認」標記）→ 異常警示 → 標註影片與統計。

Gradio 介面（src/app/app.py）與 Demo 影片都呼叫這裡。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from src.tracker import BYTETracker, TrackerConfig
from src.tracker.byte_tracker import TrackState

# Tablesort：全解析度每像素 0.056 mm；處理時縮成一半 → 每像素 0.112 mm
MM_PER_PX = 0.112


# ---------------------------------------------------------------- 偵測器
class ThresholdDetector:
    """背景相減＋門檻切割（自動標註用的同一套方法）。"""

    def __init__(self, frames_for_bg: list[np.ndarray]):
        from src.conveyor.build_gt import detect, segment
        self._detect = detect
        gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_for_bg]
        self.bg = np.median(np.stack(gray), axis=0).astype(np.float32)
        # 單顆面積：不碰上下緣的連通區域面積中位數（多數是單顆；胡椒粒約 830、圓柱約 1340 px）
        areas = []
        for g in gray:
            lab, n, area, _ = segment(g, self.bg)
            for j in range(1, n):
                ys = np.nonzero(lab == j)[0]
                if area[j] >= 250 and ys.min() > 2 and ys.max() < lab.shape[0] - 3:
                    areas.append(area[j])
        self.unit = float(np.median(areas)) if areas else 830.0

    def __call__(self, frame):
        return self._detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.bg, self.unit)


class YoloDetector:
    def __init__(self, weights, conf=0.05, imgsz=1152, classes=None):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.conf, self.imgsz, self.classes = conf, imgsz, classes

    def __call__(self, frame):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=0.6, verbose=False,
                               classes=self.classes)[0]
        b = r.boxes.xyxy.cpu().numpy()
        s = r.boxes.conf.cpu().numpy()
        return np.c_[b, s] if len(b) else np.zeros((0, 5))


def parse_prompts(text: str) -> dict[str, list[str]]:
    """期中 Owl_Sam 的提示格式：逗號分隔類別，'|' 分隔同一類別的同義描述；類別名稱取第一個描述。
    例：'a peppercorn|a small round seed, a green cylinder' → 兩個類別。"""
    out = {}
    for part in text.split(","):
        syn = [x.strip() for x in part.split("|") if x.strip()]
        if syn:
            out[syn[0]] = syn
    return out


class OwlPipelineDetector:
    """開放詞彙偵測（OWLv2 零樣本）。分數校正：原始分數門檻 raw_thr 對應到 ByteTrack 的新軌跡門檻 0.6
    （s' = min(1, s × 0.6 / raw_thr)），比它低的框進入第二階段的低信心區間。回傳 (N,6)：框、校正後分數、類別。"""

    def __init__(self, model="owlv2-b16"):
        from src.detect.owl import OwlDetector
        self.owl = OwlDetector(model)
        self.class_names: list[str] = []
        self.scale = 1.0
        self.raw_thr = 0.03

    def configure(self, prompt_text: str, raw_thr: float, max_area_frac: float | None = None,
                  contain_frac: float | None = None):
        prompts = parse_prompts(prompt_text)
        if not prompts:
            raise ValueError("請輸入至少一個文字提示")
        if prompts != getattr(self, "_prompts", None):
            self.owl.set_prompts(prompts)
            self._prompts = prompts
        self.class_names = list(prompts)
        self.raw_thr = float(raw_thr)
        self.scale = 0.6 / self.raw_thr
        self.max_area_frac = max_area_frac   # 去掉把一整堆框成一個的大框（超過畫面此比例）
        self.contain_frac = contain_frac     # 去掉大部分落在分數更高的框裡的小框（行李箱的把手、吊牌）

    def __call__(self, frame):
        d = self.owl(frame, threshold=self.raw_thr * 0.1 / 0.6)   # 只留校正後 ≥ 0.1 的框
        if len(d) and getattr(self, "max_area_frac", None):
            H, W = frame.shape[:2]
            d = d[(d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]) <= self.max_area_frac * H * W]
        if len(d) > 1 and getattr(self, "contain_frac", None):
            d = d[np.argsort(-d[:, 4])]
            keep = []
            for i, b in enumerate(d):
                area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
                inside = any(max(0.0, min(b[2], d[j, 2]) - max(b[0], d[j, 0])) *
                             max(0.0, min(b[3], d[j, 3]) - max(b[1], d[j, 1])) / area >= self.contain_frac for j in keep)
                if not inside:
                    keep.append(i)
            d = d[keep]
        if len(d):
            d[:, 4] = np.minimum(1.0, d[:, 4] * self.scale)
        return d


def _iou_one(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


# ---------------------------------------------------------------- 設定與結果
@dataclass
class MonitorConfig:
    line_y_frac: float = 0.75        # 計數線位置（畫面高度比例；line_axis="v" 時為寬度比例）
    line_axis: str = "h"             # "h" 水平線（上下穿越）｜"v" 垂直線（左右穿越）
    line_dir: int = 1                # 輸送帶計數方向：1 座標變大（往下／往右）｜-1 座標變小（往上／往左）
    mm_per_px: float | None = MM_PER_PX   # 像素換算成 mm；None（網路影片不知道實際尺寸）時不顯示輸送帶速度
    roi: list | None = None          # 偵測範圍（多邊形，畫面比例座標）：中心點在範圍外的偵測框不進追蹤器
    fps: float = 192.9               # 影片實際幀率（換算速度、產量用）
    tracker: TrackerConfig = field(default_factory=lambda: TrackerConfig(belt_prior=True, assoc="center", shape_from_det=True))
    touch_gap_px: float = 4.0        # 兩工件框間距小於此值視為接觸
    stall_ratio: float = 0.3         # 速度低於輸送帶速度的此比例視為滯留
    stall_frames: int = 10           # 連續滯留幀數門檻
    draw_trails: int = 12            # 軌跡尾巴長度（幀）
    mode: str = "conveyor"           # 'conveyor'／'people'／'scene'（見 Monitor）


@dataclass
class CountEvent:
    frame: int
    track_id: int
    flags: list[str]
    label: str | None = None         # 開放詞彙偵測：整條軌跡多數決的類別

    @property
    def uncertain(self):
        return bool(self.flags)


@dataclass
class MonitorResult:
    events: list[CountEvent]
    alerts: list[dict]
    per_frame: list[dict]
    belt_v: np.ndarray | None
    frames: int
    classes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- 主流程
COL_OK = (0, 170, 40)          # BGR
COL_WARN = (0, 140, 255)
COL_ALERT = (60, 60, 220)
COL_TRK = (224, 125, 37)       # 藍 #257de0（BGR）
COL_CLS2 = (172, 127, 238)     # 粉 #ee7fac（BGR）：場景模式第二個類別
COL_LINE = (60, 60, 60)


def short_name(c: str) -> str:
    return c if len(c) <= 12 else c.split()[-1]


class Monitor:
    """逐幀處理：step(影格, 偵測框) → 追蹤、計數、警示，回傳標註後的影格；finish() 取得結果。

    mode：'conveyor' 單向越線＋外推＋接觸／滯留警示；'people' 雙向越線、不發警示；
          'scene' 不計越線，只統計畫面上正在追蹤的物件數（期中的螺絲影片）。"""

    def __init__(self, cfg: MonitorConfig, classes: list[str] | None = None):
        self.cfg = cfg
        self.trk = BYTETracker(cfg.tracker)
        self.classes = list(classes or [])
        self.events: list[CountEvent] = []
        self.alerts: list[dict] = []
        self.per_frame: list[dict] = []
        self.counted: set[int] = set()
        self.last_y: dict[int, float] = {}
        self.stall_run: dict[int, int] = {}
        self.stalled: set[int] = set()
        self.touching_active: set[tuple] = set()
        self.votes: dict[int, dict[int, float]] = {}     # 軌跡 → {類別: 累計分數}（整條軌跡投票）
        self.line_y = None
        self.f = 0

    def label_of(self, tid):
        v = self.votes.get(tid)
        return self.classes[max(v, key=v.get)] if self.classes and v else None

    def step(self, frame, dets, render=True):
        cfg, trk = self.cfg, self.trk
        self.f += 1
        f = self.f
        H, W = frame.shape[:2]
        self.line_y = (W if cfg.line_axis == "v" else H) * cfg.line_y_frac if self.line_y is None else self.line_y
        line_y = self.line_y
        dets = np.asarray(dets, dtype=float)
        if dets.ndim != 2 or dets.shape[1] < 5:
            dets = dets.reshape(-1, 5)
        if cfg.roi and len(dets):
            poly = roi_px(cfg.roi, W, H)
            inside = [cv2.pointPolygonTest(poly, ((d[0] + d[2]) / 2, (d[1] + d[3]) / 2), False) >= 0 for d in dets]
            dets = dets[np.array(inside, dtype=bool)]
        tracks = trk.update(dets[:, :5] if len(dets) else np.zeros((0, 5)))
        if dets.shape[1] >= 6 and len(dets):   # 有類別：每條軌跡對到的偵測框，依分數投票給它的類別
            for t in tracks:
                ious = [_iou_one(t.tlbr, d) for d in dets[:, :4]]
                j = int(np.argmax(ious))
                if ious[j] >= 0.5:
                    v_t = self.votes.setdefault(t.track_id, {})
                    v_t[int(dets[j, 5])] = v_t.get(int(dets[j, 5]), 0.0) + float(dets[j, 4])
        v = trk.belt_velocity()
        speed = float(np.linalg.norm(v)) if v is not None and cfg.mode == "conveyor" else 0.0

        # ---- 越線計數（含確認前的第一個位置；確認當下回頭檢查）
        for t in (trk.all_confirmed() if cfg.mode != "scene" else []):
            if t.track_id in self.counted or len(t.history) < 2:
                continue
            ys = [h[1] if cfg.line_axis == "v" else h[2] for h in t.history]
            fwd = any(a < line_y <= b for a, b in zip(ys[:-1], ys[1:]))
            back = any(b < line_y <= a for a, b in zip(ys[:-1], ys[1:]))
            crossed = (fwd or back) if cfg.mode == "people" else (fwd if cfg.line_dir > 0 else back)
            predicted = False
            if cfg.mode == "conveyor" and not crossed and t.state != TrackState.Tracked and t.mean is not None:
                L = W if cfg.line_axis == "v" else H
                nxt = ys[-1] + t.mean[4 if cfg.line_axis == "v" else 5]
                if (ys[-1] < line_y and nxt >= L * 0.95) if cfg.line_dir > 0 else (ys[-1] > line_y and nxt <= L * 0.05):
                    crossed, predicted = True, True     # 低幀率：最後一次看到在線前，下一步已離開畫面
            if crossed:
                self.counted.add(t.track_id)
                flags = []
                if predicted:
                    flags.append("外推越線")
                if t.low_recovered:
                    flags.append("低信心框接回")
                if t.refound:
                    flags.append("遺失後找回")
                if len(t.history) <= 2:
                    flags.append("軌跡過短")
                self.events.append(CountEvent(f, t.track_id, flags, self.label_of(t.track_id)))

        # ---- 接觸警示：框之間距離太近（光學分選時會一起被噴走）
        now_touch = set()
        if cfg.mode == "conveyor":
            boxes = [(t.track_id, t.tlbr) for t in tracks]
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i][1], boxes[j][1]
                    gx = max(a[0], b[0]) - min(a[2], b[2])
                    gy = max(a[1], b[1]) - min(a[3], b[3])
                    if max(gx, gy) < cfg.touch_gap_px:
                        now_touch.add(tuple(sorted((boxes[i][0], boxes[j][0]))))
        for pair in now_touch - self.touching_active:
            self.alerts.append({"frame": f, "type": "工件接觸", "ids": list(pair)})
        self.touching_active = now_touch

        # ---- 滯留／卡料：沿輸送帶方向的速度遠低於輸送帶速度
        if speed > 1 and cfg.mode == "conveyor":
            u = v / speed
            for t in tracks:
                proj = float(np.dot(t.center, u))
                if t.track_id in self.last_y:
                    sp = proj - self.last_y[t.track_id]
                    self.stall_run[t.track_id] = self.stall_run.get(t.track_id, 0) + 1 if sp < cfg.stall_ratio * speed else 0
                    if self.stall_run[t.track_id] >= cfg.stall_frames and t.track_id not in self.stalled:
                        self.stalled.add(t.track_id)
                        self.alerts.append({"frame": f, "type": "滯留／卡料", "ids": [t.track_id]})
                self.last_y[t.track_id] = proj

        by_cls = {}
        if self.classes:
            for t in tracks:
                c = self.label_of(t.track_id)
                if c:
                    by_cls[c] = by_cls.get(c, 0) + 1
        self.per_frame.append({"frame": f, "n_dets": int(len(dets)), "n_tracks": len(tracks),
                               "count": len(self.events), "uncertain": sum(e.uncertain for e in self.events),
                               "belt_mm_s": speed * (cfg.mm_per_px or 0) * cfg.fps, "by_class": by_cls,
                               "tracks": [(t.track_id, *map(float, t.tlbr)) for t in tracks]})
        if not render:
            return None
        names = {t.track_id: self.label_of(t.track_id) for t in tracks} if len(self.classes) > 1 else {}
        return draw(frame, tracks, trk, line_y, self.events, now_touch, self.stalled, speed, cfg,
                    {k: v for k, v in names.items() if v}, self.classes)

    def finish(self) -> MonitorResult:
        return MonitorResult(self.events, self.alerts, self.per_frame, self.trk.belt_velocity(), self.f, self.classes)


def run_monitor(frames: Iterable[np.ndarray], detector: Callable, cfg: MonitorConfig,
                writer: Callable[[np.ndarray], None] | None = None,
                progress: Callable[[int], None] | None = None) -> MonitorResult:
    m = Monitor(cfg, getattr(detector, "class_names", None))
    for frame in frames:
        im = m.step(frame, detector(frame), render=writer is not None)
        if writer is not None:
            writer(im)
        if progress is not None:
            progress(m.f)
    return m.finish()


class PerFrameCounter:
    """期中做法：每一幀各自偵測、各自計數，不追蹤（數字會隨偵測結果跳動）。"""

    def __init__(self, classes: list[str] | None = None, thr: float = 0.6):
        self.classes = list(classes or [])
        self.thr = thr
        self.per_frame: list[dict] = []

    def step(self, frame, dets, render=True):
        d = np.asarray(dets, dtype=float)
        d = d[d[:, 4] >= self.thr] if d.ndim == 2 and len(d) else np.zeros((0, 6))
        by_cls = {}
        for r in d:
            c = self.classes[int(r[5])] if self.classes and d.shape[1] >= 6 else "object"
            by_cls[c] = by_cls.get(c, 0) + 1
        self.per_frame.append({"frame": len(self.per_frame) + 1, "n": int(len(d)), "by_class": by_cls,
                               "boxes": [tuple(map(float, r[:4])) for r in d]})
        if not render:
            return None
        im = frame.copy()
        for r in d:
            k = int(r[5]) if d.shape[1] >= 6 else 0
            col = COL_TRK if k == 0 else COL_CLS2
            x1, y1, x2, y2 = map(int, r[:4])
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
            if len(self.classes) > 1:
                cv2.putText(im, short_name(self.classes[k]), (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, col, 2, cv2.LINE_AA)
        _panel(im, f"this frame {len(d)}" + _cls_text(by_cls, self.classes))
        return im


def _cls_text(by_cls, classes):
    if len(classes) < 2:
        return ""
    return "  (" + ", ".join(f"{short_name(c)} {by_cls.get(c, 0)}" for c in classes) + ")"


def _panel(im, text):
    # 資訊列畫在底部（Gradio 影片元件的標籤會蓋住畫面上緣）
    H, W = im.shape[:2]
    cv2.rectangle(im, (0, H - 34), (W, H), (255, 255, 255), -1)
    cv2.putText(im, text, (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (25, 25, 25), 2, cv2.LINE_AA)


def roi_px(roi, W, H):
    return np.array([[x * W, y * H] for x, y in roi], dtype=np.float32)


def draw(frame, tracks, trk, line_y, events, touching, stalled, speed, cfg, names=None, classes=()):
    im = frame.copy()
    H, W = im.shape[:2]
    if cfg.roi:                      # 偵測範圍：白色虛線感的細框
        cv2.polylines(im, [roi_px(cfg.roi, W, H).astype(np.int32)], True, (235, 235, 235), 2, cv2.LINE_AA)
    scene = cfg.mode == "scene"
    if not scene:
        p1, p2 = ((int(line_y), 0), (int(line_y), H)) if cfg.line_axis == "v" else ((0, int(line_y)), (W, int(line_y)))
        cv2.line(im, p1, p2, COL_LINE, 2, cv2.LINE_AA)
    touch_ids = {i for p in touching for i in p}
    flagged = {e.track_id for e in events if e.uncertain}
    counted = {e.track_id for e in events}
    classes = list(classes)
    for t in tracks:
        x1, y1, x2, y2 = map(int, t.tlbr)
        if scene:
            name = (names or {}).get(t.track_id)
            col = COL_CLS2 if (name and classes and classes.index(name) == 1) else COL_TRK
        else:
            col = COL_ALERT if (t.track_id in stalled or t.track_id in touch_ids) else \
                COL_WARN if t.track_id in flagged else COL_OK if t.track_id in counted else COL_TRK
        hist = [(int(h[1]), int(h[2])) for h in t.history[-cfg.draw_trails:]]
        for p, q in zip(hist[:-1], hist[1:]):
            cv2.line(im, p, q, col, 2, cv2.LINE_AA)
        cv2.rectangle(im, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        tag = str(t.track_id) + (f" {short_name(names[t.track_id])}" if names and t.track_id in names else "")
        cv2.putText(im, tag, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    if scene:
        by = {}
        for t in tracks:
            c = (names or {}).get(t.track_id)
            if c:
                by[c] = by.get(c, 0) + 1
        panel = f"tracked {len(tracks)}" + _cls_text(by, classes)
    elif cfg.mode == "people":
        panel = f"count {len(events)}  (check {sum(e.uncertain for e in events)})"
    else:
        n, u = len(events), sum(e.uncertain for e in events)
        panel = f"count {n}  (check {u})"
        if cfg.mm_per_px:            # 網路影片不知道實際尺寸，不顯示輸送帶速度
            panel += "   belt " + (f"{speed * cfg.mm_per_px * cfg.fps / 1000:.2f} m/s" if speed > 0 else "n/a")
    _panel(im, panel)
    return im


# ---------------------------------------------------------------- 讀取來源
def iter_video(path, max_frames=None):
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        i += 1
        yield fr
    cap.release()


def iter_tablesort(folder, start=1, step=1, max_frames=None):
    from src.conveyor.frames import list_frames, load_frame
    paths = list_frames(folder)[start - 1::step]
    if max_frames:
        paths = paths[:max_frames]
    for p in paths:
        yield load_frame(p)


class VideoWriter:
    """cv2.VideoWriter 不支援中文路徑：先寫到暫存資料夾，close() 時再搬到目標位置。"""

    def __init__(self, path, fps, size):
        import tempfile
        self.path = Path(path)
        fd, tmp = tempfile.mkstemp(suffix=self.path.suffix or ".mp4")
        import os
        os.close(fd)
        self.tmp = Path(tmp)
        self.w = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def __call__(self, im):
        self.w.write(im)

    def close(self):
        import shutil
        self.w.release()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(self.tmp), str(self.path))
