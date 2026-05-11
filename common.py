#!/usr/bin/env python3
"""
Common helpers for the one-shot face swap pipeline.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import savgol_filter


IMG_EXT = ".png"


def ensure_dir(path: str | Path, empty: bool = False) -> Path:
    p = Path(path)
    if empty and p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def run(cmd: List[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def video_info(path: str | Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"fps": fps, "frames": frames, "width": width, "height": height}


def extract_frames(video: str | Path, frames_dir: str | Path) -> Dict[str, Any]:
    frames_dir = ensure_dir(frames_dir, empty=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imwrite(str(Path(frames_dir) / f"{n:06d}{IMG_EXT}"), frame)
        n += 1
    cap.release()
    return {"fps": fps, "frames": n, "width": width, "height": height}


def list_frames(frames_dir: str | Path) -> List[Path]:
    return sorted(Path(frames_dir).glob(f"*{IMG_EXT}"))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a.astype(float)
    bx1, by1, bx2, by2 = b.astype(float)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / max(1.0, area_a + area_b - inter)


def cosine(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    a = a.astype(np.float32).reshape(-1)
    b = b.astype(np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def smooth_array(arr: np.ndarray, window: int, poly: int = 2) -> np.ndarray:
    """Smooth over time while preserving NaNs by linear interpolation first."""
    x = arr.astype(np.float32).copy()
    if len(x) < 5 or window <= 3:
        return x
    flat = x.reshape((x.shape[0], -1))
    idx = np.arange(len(flat))
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col)
        if ok.sum() == 0:
            continue
        if ok.sum() < len(col):
            col[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
        flat[:, j] = col
    win = int(window)
    if win % 2 == 0:
        win += 1
    win = min(win, len(flat) if len(flat) % 2 == 1 else len(flat) - 1)
    if win <= poly + 2:
        return flat.reshape(x.shape)
    return savgol_filter(flat, window_length=win, polyorder=poly, axis=0, mode="interp").reshape(x.shape)


def clamp_box(box: np.ndarray, w: int, h: int) -> np.ndarray:
    b = box.astype(np.float32).copy()
    b[0::2] = np.clip(b[0::2], 0, w - 1)
    b[1::2] = np.clip(b[1::2], 0, h - 1)
    return b


def make_face_blend_mask(shape: Tuple[int, int], bbox: np.ndarray, kps: np.ndarray, blur: int = 35, erode: int = 0) -> np.ndarray:
    """
    Conservative oval face mask. It intentionally excludes much of hair/background.
    Foreground occluders can later be subtracted from this mask.
    """
    h, w = shape[:2]
    x1, y1, x2, y2 = clamp_box(bbox, w, h)
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    # Use eye/mouth landmarks when present to lower the center slightly but keep profile stable.
    if kps is not None and np.isfinite(kps).all() and kps.shape[0] >= 5:
        cx = float(np.mean(kps[[0, 1, 3, 4], 0]))
        cy = float((np.mean(kps[[0, 1], 1]) * 0.35) + (np.mean(kps[[3, 4], 1]) * 0.65))
    mask = np.zeros((h, w), dtype=np.uint8)
    axes = (int(bw * 0.42), int(bh * 0.56))
    cv2.ellipse(mask, (int(cx), int(cy)), axes, 0, 0, 360, 255, -1)
    if erode > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode * 2 + 1, erode * 2 + 1))
        mask = cv2.erode(mask, kernel)
    if blur > 0:
        k = int(blur)
        if k % 2 == 0:
            k += 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask


def feather_blend(base: np.ndarray, swapped: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    alpha = (mask_u8.astype(np.float32) / 255.0)[..., None]
    out = swapped.astype(np.float32) * alpha + base.astype(np.float32) * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def read_mask(path: Path, shape: Tuple[int, int]) -> np.ndarray:
    if not path.exists():
        return np.zeros(shape, dtype=np.uint8)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return np.zeros(shape, dtype=np.uint8)
    if m.shape[:2] != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m


def write_video_from_frames(frames_dir: str | Path, output_path: str | Path, fps: float, crf: int = 16) -> None:
    frames_dir = Path(frames_dir)
    pattern = str(frames_dir / f"%06d{IMG_EXT}")
    run([
        "ffmpeg", "-y", "-framerate", f"{fps:.6f}", "-i", pattern,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", str(crf),
        str(output_path)
    ])


def mux_audio(video_no_audio: str | Path, original_video: str | Path, output_path: str | Path) -> None:
    # If the input has no audio, ffmpeg still succeeds because of '?' on audio map.
    run([
        "ffmpeg", "-y", "-i", str(video_no_audio), "-i", str(original_video),
        "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-shortest",
        str(output_path)
    ])


def save_json(path: str | Path, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
