"""Tablesort 原始幀讀取：Bayer → BGR，縮為一半解析度。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SCALE = 0.5            # 2320x1728 → 1160x864
BELT_X = (40, 1050)    # 半解析度下輸送帶的 x 範圍（左右為金屬側欄）


def imread_any(path) -> np.ndarray:
    """cv2.imread 不支援中文路徑，改用 imdecode。"""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


# 感光元件未做白平衡（背景 B,G,R ≈ 181,225,157）；以背景亮度換算各通道增益，使白色輸送帶呈中性灰
WB_GAIN = np.array([225.5 / 181.4, 1.0, 225.5 / 157.5], dtype=np.float32)


def load_frame(path, scale: float = SCALE) -> np.ndarray:
    raw = imread_any(path)
    if raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_BayerGB2BGR)
        bgr = np.clip(bgr.astype(np.float32) * WB_GAIN, 0, 255).astype(np.uint8)
    else:
        bgr = raw
    if scale != 1.0:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return bgr


def list_frames(folder) -> list[Path]:
    return sorted(Path(folder).glob("*.png"))
