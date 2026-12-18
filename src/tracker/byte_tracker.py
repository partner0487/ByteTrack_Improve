"""ByteTrack（可切換設定的獨立版）。

改寫自 ByteTrack 官方程式碼 (MIT License, Copyright (c) 2021 Yifu Zhang)
https://github.com/ifzhang/ByteTrack  yolox/tracker/byte_tracker.py, matching.py

預設設定 (TrackerConfig()) 與官方行為相同；另加產線用的開關：
  high_only        只用高信心框（老師指定的比較組，關掉第二階段低信心框關聯）
  belt_prior       輸送帶速度先驗：新軌跡、未確認軌跡用目前估計的輸送帶速度初始化
  assoc            'iou'（官方）或 'center'：以 Kalman 預測位置的中心距離關聯
  occlusion_zones  遮擋區 [(x1,y1,x2,y2), ...]：預測位置在遮擋區內的遺失軌跡延長等待
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import lap
import numpy as np

from .kalman_filter import KalmanFilter


class TrackState:
    New, Tracked, Lost, Removed = 0, 1, 2, 3


@dataclass
class TrackerConfig:
    track_thresh: float = 0.5   # 高信心門檻
    low_thresh: float = 0.1     # 低信心下限
    match_thresh: float = 0.8   # 第一階段關聯成本上限
    track_buffer: int = 30      # 遺失後保留幀數（以 30 fps 為基準）
    frame_rate: float = 30.0
    fuse_score: bool = True     # 官方 MOT17 設定 (非 mot20)
    high_only: bool = False
    belt_prior: bool = False
    belt_velocity: tuple | None = None   # 已知輸送帶速度 (vx, vy) px/幀；None 則線上估計
    belt_window: int = 30                # 位移投票累積的相鄰幀組數
    assoc: str = "iou"          # 'iou' | 'center'
    center_gate: float = 1.0    # center 模式：距離 / (gate × 框長邊) 為成本
    shape_from_det: bool = False  # 框的形狀（寬高比、高）直接採用這一幀的偵測，只濾波位置
    occlusion_zones: list = field(default_factory=list)
    occlusion_extra: int = 60   # 遮擋區內遺失軌跡額外保留的幀數


class STrack:
    _count = 0
    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score):
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False
        self.score = float(score)
        self.tracklet_len = 0
        self.state = TrackState.New
        self.track_id = 0
        self.frame_id = 0
        self.start_frame = 0
        self.low_recovered = 0   # 曾被低信心框接回的次數（給「待確認」用）
        self.refound = 0         # 遺失後找回的次數
        self.history = []        # [(frame_id, cx, cy)]，含尚未確認時的第一個位置（計數用）

    @classmethod
    def next_id(cls):
        cls._count += 1
        return cls._count

    @classmethod
    def reset_id(cls):
        cls._count = 0

    @property
    def end_frame(self):
        return self.frame_id

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed

    @staticmethod
    def multi_predict(stracks):
        if not stracks:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_cov = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i][7] = 0
        multi_mean, multi_cov = STrack.shared_kalman.multi_predict(multi_mean, multi_cov)
        for i, (m, c) in enumerate(zip(multi_mean, multi_cov)):
            stracks[i].mean, stracks[i].covariance = m, c

    def activate(self, kf, frame_id, init_vel=None, track_id=None):
        self.kalman_filter = kf
        self.track_id = track_id if track_id is not None else self.next_id()
        self.mean, self.covariance = kf.initiate(self.tlwh_to_xyah(self._tlwh))
        if init_vel is not None:
            self.mean[4:6] = init_vel
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id
        self._log()

    def _snap_shape(self, new_track):
        """工件進出畫面時框被邊界裁切、圓柱會旋轉，形狀變化快；Kalman 對形狀平滑太慢，
        輸出的框會比實際寬好幾倍。中心距離模式不靠形狀配對，所以形狀直接用偵測值。"""
        a, h = self.tlwh_to_xyah(new_track.tlwh)[2:4]
        self.mean[2], self.mean[3] = a, h
        self.mean[6] = self.mean[7] = 0.0

    def re_activate(self, new_track, frame_id, snap=False):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh))
        if snap:
            self._snap_shape(new_track)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.score = new_track.score
        self.refound += 1
        self._log()

    def update(self, new_track, frame_id, snap=False):
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh))
        if snap:
            self._snap_shape(new_track)
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        self._log()

    def _log(self):
        c = self.center
        self.history.append((self.frame_id, float(c[0]), float(c[1])))

    @property
    def tlwh(self):
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self):
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @property
    def center(self):
        t = self.tlwh
        return t[:2] + t[2:] / 2

    @staticmethod
    def tlwh_to_xyah(tlwh):
        ret = np.asarray(tlwh, dtype=np.float64).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr, dtype=np.float64).copy()
        ret[2:] -= ret[:2]
        return ret

    def __repr__(self):
        return f"OT_{self.track_id}_({self.start_frame}-{self.end_frame})"


# ---------------------------------------------------------------- matching
def bbox_ious(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1, 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1, 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    area_b = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def iou_distance(atracks, btracks):
    return 1 - bbox_ious([t.tlbr for t in atracks], [t.tlbr for t in btracks])


def center_distance(atracks, btracks, gate):
    """中心距離成本：距離 / (gate × 軌跡框長邊)。< 1 表示在閘門內。"""
    if not atracks or not btracks:
        return np.zeros((len(atracks), len(btracks)))
    ca = np.array([t.center for t in atracks])
    cb = np.array([t.center for t in btracks])
    size = np.array([max(t.tlwh[2], t.tlwh[3]) for t in atracks])
    d = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
    return d / (gate * size[:, None])


def fuse_score(cost, detections):
    if cost.size == 0:
        return cost
    scores = np.array([d.score for d in detections])[None, :]
    return 1 - (1 - cost) * scores


def linear_assignment(cost, thresh):
    if cost.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost.shape[0])), tuple(range(cost.shape[1]))
    _, x, y = lap.lapjv(cost, extend_cost=True, cost_limit=thresh)
    matches = np.asarray([[i, m] for i, m in enumerate(x) if m >= 0], dtype=int).reshape(-1, 2)
    return matches, np.where(x < 0)[0], np.where(y < 0)[0]


# ---------------------------------------------------------------- tracker
class BYTETracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.tracked_stracks: list[STrack] = []
        self.lost_stracks: list[STrack] = []
        self.removed_stracks: list[STrack] = []
        self.frame_id = 0
        self._next_id = 0
        self.det_thresh = self.cfg.track_thresh + 0.1
        self.max_time_lost = int(self.cfg.frame_rate / 30.0 * self.cfg.track_buffer)
        self.kalman_filter = KalmanFilter()
        self._belt_v = None if self.cfg.belt_velocity is None else np.asarray(self.cfg.belt_velocity, float)
        self._prev_centers = None
        self._disp_hist = deque(maxlen=self.cfg.belt_window)
        self._size_hist = deque(maxlen=self.cfg.belt_window)
        STrack.reset_id()

    # ---- 產線改良：輸送帶速度與遮擋區
    def _observe_belt(self, centers, sizes):
        """由相鄰兩幀高信心偵測框估計輸送帶速度（不依賴軌跡，避免「軌跡確認不了 → 速度估不出來」的循環）。

        時間累積的位移投票：最近 belt_window 組相鄰幀中，前後幀所有框兩兩相減的位移全部放進二維直方圖，
        取票數最多的格子。輸送帶上每個工件、每一組相鄰幀的位移都一樣，票會持續累積；配錯的組合每次落在
        不同位置，累積不起來。所以位移大於工件間距（高速／低 FPS）、或畫面中工件很少時仍估得準。"""
        prev, self._prev_centers = self._prev_centers, centers
        if self.cfg.belt_velocity is not None or prev is None or len(prev) == 0 or len(centers) == 0:
            return
        self._disp_hist.append((centers[None, :, :] - prev[:, None, :]).reshape(-1, 2))
        self._size_hist.append(float(np.median(sizes)))
        d = np.concatenate(self._disp_hist)
        bin_w = max(4.0, 0.5 * float(np.median(self._size_hist)))
        keys = np.floor(d / bin_w).astype(int)
        uniq, cnt = np.unique(keys, axis=0, return_counts=True)
        # 相鄰格合併計票（避免真實位移剛好落在格線上被拆票）
        lut = {tuple(k): c for k, c in zip(uniq, cnt)}
        score = np.array([sum(lut.get((k[0] + dx, k[1] + dy), 0) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                          for k in uniq])
        best = score.argmax()
        if score[best] < 3:          # 至少三票才採用
            return
        near = np.abs(keys - uniq[best]).max(axis=1) <= 1
        self._belt_v = d[near].mean(axis=0)

    def belt_velocity(self):
        if self.cfg.belt_velocity is not None:
            return np.asarray(self.cfg.belt_velocity, float)
        return self._belt_v

    def _in_occlusion(self, track):
        cx, cy = track.center
        return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in self.cfg.occlusion_zones)

    def _dist(self, tracks, dets):
        if self.cfg.assoc == "center":
            return center_distance(tracks, dets, self.cfg.center_gate)
        return iou_distance(tracks, dets)

    def _thr(self, iou_thr):
        # center 模式成本 < 1 代表在閘門內，統一用 1.0
        return 1.0 if self.cfg.assoc == "center" else iou_thr

    def update(self, dets: np.ndarray):
        """dets: (N,5) [x1,y1,x2,y2,score]（原圖座標）。回傳已確認、正在追蹤的 STrack。"""
        cfg = self.cfg
        self.frame_id += 1
        activated, refind, lost, removed = [], [], [], []

        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        scores, bboxes = dets[:, 4], dets[:, :4]
        high = scores > cfg.track_thresh
        second = (scores > cfg.low_thresh) & (scores < cfg.track_thresh)
        detections = [STrack(STrack.tlbr_to_tlwh(b), s) for b, s in zip(bboxes[high], scores[high])]
        det_second = [] if cfg.high_only else [
            STrack(STrack.tlbr_to_tlwh(b), s) for b, s in zip(bboxes[second], scores[second])]

        if cfg.belt_prior:
            hb = bboxes[high]
            self._observe_belt(np.stack([(hb[:, 0] + hb[:, 2]) / 2, (hb[:, 1] + hb[:, 3]) / 2], axis=1),
                               np.maximum(hb[:, 2] - hb[:, 0], hb[:, 3] - hb[:, 1]))

        unconfirmed = [t for t in self.tracked_stracks if not t.is_activated]
        tracked = [t for t in self.tracked_stracks if t.is_activated]

        # Step 2: 第一階段，高信心框
        pool = joint_stracks(tracked, self.lost_stracks)
        STrack.multi_predict(pool)
        if cfg.belt_prior:
            STrack.multi_predict(unconfirmed)  # 官方不預測未確認軌跡；有速度先驗時要預測
        dists = self._dist(pool, detections)
        if cfg.fuse_score and cfg.assoc == "iou":
            dists = fuse_score(dists, detections)
        matches, u_track, u_det = linear_assignment(dists, self._thr(cfg.match_thresh))
        for it, idet in matches:
            t, d = pool[it], detections[idet]
            if t.state == TrackState.Tracked:
                t.update(d, self.frame_id, cfg.shape_from_det); activated.append(t)
            else:
                t.re_activate(d, self.frame_id, cfg.shape_from_det); refind.append(t)

        # Step 3: 第二階段，低信心框接回
        r_tracked = [pool[i] for i in u_track if pool[i].state == TrackState.Tracked]
        dists = self._dist(r_tracked, det_second)
        matches, u_track, _ = linear_assignment(dists, self._thr(0.5))
        for it, idet in matches:
            t, d = r_tracked[it], det_second[idet]
            t.low_recovered += 1
            if t.state == TrackState.Tracked:
                t.update(d, self.frame_id, cfg.shape_from_det); activated.append(t)
            else:
                t.re_activate(d, self.frame_id, cfg.shape_from_det); refind.append(t)
        for it in u_track:
            t = r_tracked[it]
            if t.state != TrackState.Lost:
                t.mark_lost(); lost.append(t)

        # 未確認軌跡
        detections = [detections[i] for i in u_det]
        dists = self._dist(unconfirmed, detections)
        if cfg.fuse_score and cfg.assoc == "iou":
            dists = fuse_score(dists, detections)
        matches, u_unconf, u_det = linear_assignment(dists, self._thr(0.7))
        for it, idet in matches:
            unconfirmed[it].update(detections[idet], self.frame_id, cfg.shape_from_det); activated.append(unconfirmed[it])
        for it in u_unconf:
            unconfirmed[it].mark_removed(); removed.append(unconfirmed[it])

        # Step 4: 新軌跡
        init_v = self.belt_velocity() if cfg.belt_prior else None
        for idet in u_det:
            t = detections[idet]
            if t.score < self.det_thresh:
                continue
            self._next_id += 1      # 每個追蹤器自己從 1 編號（同一個程式裡跑多個追蹤器時 ID 不會互相影響）
            t.activate(self.kalman_filter, self.frame_id, init_v, track_id=self._next_id)
            activated.append(t)

        # Step 5: 遺失太久的刪除（遮擋區內延長）
        for t in self.lost_stracks:
            limit = self.max_time_lost
            if cfg.occlusion_zones and self._in_occlusion(t):
                limit += cfg.occlusion_extra
            if self.frame_id - t.end_frame > limit:
                t.mark_removed(); removed.append(t)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
        return [t for t in self.tracked_stracks if t.is_activated]

    def all_confirmed(self):
        """所有曾經確認過的軌跡（含已遺失、已刪除），供計數用。"""
        seen, out = set(), []
        for t in self.tracked_stracks + self.lost_stracks + self.removed_stracks:
            if t.is_activated and t.track_id not in seen:
                seen.add(t.track_id)
                out.append(t)
        return out


def joint_stracks(a, b):
    seen = {t.track_id for t in a}
    return a + [t for t in b if t.track_id not in seen and not seen.add(t.track_id)]


def sub_stracks(a, b):
    drop = {t.track_id for t in b}
    return [t for t in a if t.track_id not in drop]


def remove_duplicate_stracks(sa, sb):
    pdist = iou_distance(sa, sb)
    dupa, dupb = set(), set()
    for p, q in zip(*np.where(pdist < 0.15)):
        if sa[p].frame_id - sa[p].start_frame > sb[q].frame_id - sb[q].start_frame:
            dupb.add(q)
        else:
            dupa.add(p)
    return [t for i, t in enumerate(sa) if i not in dupa], [t for i, t in enumerate(sb) if i not in dupb]
