#!/usr/bin/env python3
"""
Stage 1: slow target-video preparation.

This extracts frames, tracks one face, smooths its landmarks/box, and writes stable
blend masks. Run this BEFORE the user provides the source face photo.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from common import (
    IMG_EXT,
    cosine,
    ensure_dir,
    extract_frames,
    iou,
    list_frames,
    make_face_blend_mask,
    read_mask,
    save_json,
    smooth_array,
)


def init_insightface(ctx_id: int, det_size: int):
    from insightface.app import FaceAnalysis

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ctx_id >= 0 else ["CPUExecutionProvider"]
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
    return app


def get_hand_mask(frame_bgr: np.ndarray, mp_hands=None, dilate: int = 25) -> np.ndarray:
    """Optional MediaPipe hand mask. This helps keep hands above the swapped face."""
    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if mp_hands is None:
        return mask
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = mp_hands.process(rgb)
    if not res.multi_hand_landmarks:
        return mask
    for hand in res.multi_hand_landmarks:
        pts = []
        for lm in hand.landmark:
            pts.append([int(lm.x * w), int(lm.y * h)])
        pts = np.asarray(pts, dtype=np.int32)
        if len(pts) >= 3:
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(mask, hull, 255)
    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1, dilate * 2 + 1))
        mask = cv2.dilate(mask, k)
        mask = cv2.GaussianBlur(mask, (dilate * 2 + 1, dilate * 2 + 1), 0)
    return mask


def choose_initial_face(faces, frame_shape, initial_bbox: Optional[List[float]]):
    if not faces:
        return None
    if initial_bbox is not None:
        target = np.asarray(initial_bbox, dtype=np.float32)
        return max(faces, key=lambda f: iou(np.asarray(f.bbox), target))
    # Largest detected face by default.
    return max(faces, key=lambda f: max(1, (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))


def choose_next_face(faces, prev_box: np.ndarray, prev_emb: Optional[np.ndarray]):
    if not faces:
        return None
    def score(f):
        box = np.asarray(f.bbox, dtype=np.float32)
        emb = getattr(f, "normed_embedding", None)
        area = (box[2] - box[0]) * (box[3] - box[1])
        return 2.5 * iou(box, prev_box) + 1.5 * cosine(emb, prev_emb) + 0.0000005 * area
    return max(faces, key=score)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, help="Target video path")
    p.add_argument("--workdir", required=True, help="Output working directory")
    p.add_argument("--ctx-id", type=int, default=0, help="0 for CUDA GPU, -1 for CPU")
    p.add_argument("--det-size", type=int, default=640)
    p.add_argument("--smooth-window", type=int, default=17, help="Odd-ish temporal smoothing window in frames")
    p.add_argument("--mask-blur", type=int, default=35)
    p.add_argument("--mask-erode", type=int, default=0)
    p.add_argument("--initial-bbox", nargs=4, type=float, default=None,
                   metavar=("X1", "Y1", "X2", "Y2"),
                   help="Optional bbox on frame 0 to select the character if multiple faces exist")
    p.add_argument("--manual-occluder-mask-dir", default=None,
                   help="Optional directory of %06d.png masks. White pixels are kept from target on top of the face swap.")
    p.add_argument("--disable-hands", action="store_true", help="Disable automatic MediaPipe hand occlusion masks")
    args = p.parse_args()

    work = ensure_dir(args.workdir)
    frames_dir = ensure_dir(work / "frames")
    masks_dir = ensure_dir(work / "blend_masks", empty=True)
    occ_dir = ensure_dir(work / "occluder_masks", empty=True)

    info = extract_frames(args.video, frames_dir)
    frame_paths = list_frames(frames_dir)
    if not frame_paths:
        raise RuntimeError("No frames were extracted.")

    app = init_insightface(args.ctx_id, args.det_size)

    mp_hands = None
    if not args.disable_hands:
        try:
            import mediapipe as mp
            mp_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=4,
                model_complexity=1,
                min_detection_confidence=0.35,
                min_tracking_confidence=0.35,
            )
        except Exception as e:
            print(f"MediaPipe Hands unavailable; continuing without automatic hand masks: {e}")
            mp_hands = None

    boxes = np.full((len(frame_paths), 4), np.nan, dtype=np.float32)
    kpss = np.full((len(frame_paths), 5, 2), np.nan, dtype=np.float32)
    det_scores = np.zeros((len(frame_paths),), dtype=np.float32)

    prev_box = None
    prev_emb = None
    for idx, fp in enumerate(tqdm(frame_paths, desc="Detecting/tracking target face")):
        frame = cv2.imread(str(fp))
        faces = app.get(frame)
        if idx == 0 or prev_box is None:
            face = choose_initial_face(faces, frame.shape, args.initial_bbox)
        else:
            face = choose_next_face(faces, prev_box, prev_emb)
        if face is None:
            continue
        boxes[idx] = np.asarray(face.bbox, dtype=np.float32)
        kpss[idx] = np.asarray(face.kps, dtype=np.float32)
        det_scores[idx] = float(getattr(face, "det_score", 0.0))
        prev_box = boxes[idx]
        prev_emb = getattr(face, "normed_embedding", None)

    if np.isfinite(boxes[:, 0]).sum() < 2:
        raise RuntimeError("Could not track the target face. Try --initial-bbox or a larger --det-size.")

    boxes_sm = smooth_array(boxes, args.smooth_window)
    kpss_sm = smooth_array(kpss, args.smooth_window)

    manual_dir = Path(args.manual_occluder_mask_dir) if args.manual_occluder_mask_dir else None

    for idx, fp in enumerate(tqdm(frame_paths, desc="Writing stable blend/occlusion masks")):
        frame = cv2.imread(str(fp))
        h, w = frame.shape[:2]
        blend = make_face_blend_mask((h, w), boxes_sm[idx], kpss_sm[idx], blur=args.mask_blur, erode=args.mask_erode)

        hand_mask = get_hand_mask(frame, mp_hands)
        manual_mask = read_mask(manual_dir / f"{idx:06d}.png", (h, w)) if manual_dir else np.zeros((h, w), dtype=np.uint8)
        occ = np.maximum(hand_mask, manual_mask)

        # Foreground occluders stay intact: subtract them from the swap blend area.
        blend = (blend.astype(np.float32) * (1.0 - occ.astype(np.float32) / 255.0)).astype(np.uint8)
        cv2.imwrite(str(masks_dir / f"{idx:06d}.png"), blend)
        cv2.imwrite(str(occ_dir / f"{idx:06d}.png"), occ)

    np.savez_compressed(work / "track.npz", boxes=boxes_sm, kps=kpss_sm, det_scores=det_scores)
    save_json(work / "metadata.json", {
        "video": str(Path(args.video).resolve()),
        "fps": info["fps"],
        "frames": len(frame_paths),
        "width": info["width"],
        "height": info["height"],
        "image_ext": IMG_EXT,
        "notes": "Source-independent target cache. You can reuse this for different one-shot source photos."
    })
    print(f"Prepared target cache in: {work}")


if __name__ == "__main__":
    main()
