#!/usr/bin/env python3
"""
Stage 2: fast source-conditioned generation.

Uses exactly one source photo, the precomputed target track, and precomputed masks.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from common import (
    IMG_EXT,
    ensure_dir,
    feather_blend,
    list_frames,
    load_json,
    mux_audio,
    read_mask,
    write_video_from_frames,
)


def init_face_analyser(ctx_id: int, det_size: int):
    from insightface.app import FaceAnalysis
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ctx_id >= 0 else ["CPUExecutionProvider"]
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
    return app


def init_swapper(model_path: str, ctx_id: int):
    from insightface.model_zoo import get_model
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ctx_id >= 0 else ["CPUExecutionProvider"]
    return get_model(model_path, providers=providers)


def make_face_object(bbox: np.ndarray, kps: np.ndarray):
    # InsightFace swapper expects a Face object with bbox/kps fields.
    from insightface.app.common import Face
    return Face(bbox=bbox.astype(np.float32), kps=kps.astype(np.float32), det_score=1.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", required=True, help="Prepared target directory from prepare_target.py")
    p.add_argument("--source", required=True, help="Exactly one source face photo")
    p.add_argument("--inswapper", required=True, help="Path to inswapper_128.onnx")
    p.add_argument("--output", required=True, help="Final output video path")
    p.add_argument("--ctx-id", type=int, default=0, help="0 for CUDA GPU, -1 for CPU")
    p.add_argument("--det-size", type=int, default=640)
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--keep-temp", action="store_true")
    args = p.parse_args()

    work = Path(args.workdir)
    meta = load_json(work / "metadata.json")
    frames_dir = work / "frames"
    masks_dir = work / "blend_masks"
    frame_paths = list_frames(frames_dir)
    if not frame_paths:
        raise RuntimeError(f"No prepared frames found in {frames_dir}")

    track = np.load(work / "track.npz")
    boxes = track["boxes"]
    kpss = track["kps"]

    app = init_face_analyser(args.ctx_id, args.det_size)
    swapper = init_swapper(args.inswapper, args.ctx_id)

    source_img = cv2.imread(args.source)
    if source_img is None:
        raise RuntimeError(f"Could not read source image: {args.source}")
    source_faces = app.get(source_img)
    if len(source_faces) != 1:
        raise RuntimeError(f"The source image must contain exactly one detectable face; found {len(source_faces)}.")
    source_face = source_faces[0]

    out_frames = ensure_dir(work / "generated_frames", empty=True)

    for idx, fp in enumerate(tqdm(frame_paths, desc="Generating swapped frames")):
        frame = cv2.imread(str(fp))
        target_face = make_face_object(boxes[idx], kpss[idx])
        # paste_back=True returns a full-frame swap. We then re-blend using our stable precomputed mask.
        swapped_full = swapper.get(frame, target_face, source_face, paste_back=True)
        mask = read_mask(masks_dir / f"{idx:06d}.png", frame.shape[:2])
        out = feather_blend(frame, swapped_full, mask)
        cv2.imwrite(str(out_frames / f"{idx:06d}{IMG_EXT}"), out)

    tmp_video = work / "_no_audio.mp4"
    write_video_from_frames(out_frames, tmp_video, float(meta["fps"]), crf=args.crf)
    mux_audio(tmp_video, meta["video"], args.output)

    if not args.keep_temp:
        try:
            tmp_video.unlink(missing_ok=True)
        except Exception:
            pass
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
