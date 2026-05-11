# One-shot target-video face swap scripts

This is a local, script-only pipeline. It is designed for the strongest practical stability from a one-photo source workflow:

1. `prepare_target.py` extracts the target video frames, tracks the selected character face, smooths face geometry over time, and precomputes stable blend/occlusion masks. This stage is source-independent and can be slow.
2. `generate_swap.py` uses exactly one source photo plus the prepared target cache to generate the final swapped video quickly.

Important limitation: no one-shot pipeline can mathematically guarantee perfect zero jitter, perfect 90-degree profile identity, and perfect unknown-object occlusion from one photo. These scripts prioritize stability by caching and smoothing geometry before generation, then using that fixed geometry during the fast pass.

## Install

Use Python 3.10 or 3.11. Install FFmpeg and NVIDIA CUDA drivers first.

```bash
conda create -n oneshot-swap python=3.10 -y
conda activate oneshot-swap
pip install -r requirements.txt
```

You also need `inswapper_128.onnx`. Place it somewhere local, for example:

```bash
models/inswapper_128.onnx
```

InsightFace model weights such as `buffalo_l` are downloaded automatically by `insightface` on first run.

## Prepare the target video

```bash
python prepare_target.py \
  --video target.mp4 \
  --workdir work/target01 \
  --ctx-id 0 \
  --det-size 640 \
  --smooth-window 17 \
  --mask-blur 35
```

If multiple faces are present, select the character by giving a bounding box on frame 0:

```bash
python prepare_target.py \
  --video target.mp4 \
  --workdir work/target01 \
  --initial-bbox 420 110 615 380
```

For difficult occlusions, create optional binary masks named `000000.png`, `000001.png`, ... where white pixels mean “preserve this target foreground object above the face swap”, then run:

```bash
python prepare_target.py \
  --video target.mp4 \
  --workdir work/target01 \
  --manual-occluder-mask-dir masks/occluders
```

The script also tries automatic hand occlusion masks with MediaPipe Hands unless `--disable-hands` is used.

## Generate using exactly one source photo

```bash
python generate_swap.py \
  --workdir work/target01 \
  --source source_face.jpg \
  --inswapper models/inswapper_128.onnx \
  --output result.mp4 \
  --ctx-id 0
```

## Speed notes

On an RTX 3060, the fast pass is usually dominated by ONNX Runtime inference and x264 encoding. Lowering input resolution, using CRF 18-20, and keeping `--det-size 640` help reach the 2-4 minute target for a 2-minute video.
