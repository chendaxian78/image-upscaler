---
name: image-upscaler
description: Upscale images with local Real-ESRGAN on CPU (no watermark, no upload). Default target is 4K (long edge 3840 px); pass 7680 for 8K. Use when asked to upscale / enlarge / sharpen an image, produce a 4K or 8K version, or turn a small illustration into print-ready resolution. Supports single images and batches.
---

# Image Upscaler

Local AI super-resolution. Runs Real-ESRGAN through ONNX Runtime on the CPU, entirely
offline. **Output has no watermark** because no hosted service is involved.

## Engine choice

| Model | Size | Speed (1440×2560 → 4K, 2 vCPU) | Quality |
|---|---|---|---|
| `plus` (default) | 67 MB | ~12 min | RRDB — best detail, eyelashes/hair rebuilt as clusters |
| `small` | 5 MB | ~1 min | SRVGG — fast, slightly more "line-sharpened" look |

Rule of thumb: default to `plus`. Use `small` for previews, batch triage, or when the
user asks for speed.

## Prerequisites

1. `pip install onnxruntime numpy pillow`.
2. Model weights download automatically on first run into `~/.cache/esrgan-models/`
   (override with `ESRGAN_MODEL_DIR`). No manual step needed.
3. No GPU required; CPU execution provider is used.

## Resolution presets

- **4K (default)** — long edge 3840 px, aspect ratio preserved.
- **8K** — `--long-edge 7680`. Cost is roughly 4× the pixels; only worth it for
  large-format output, deep cropping, or 100% inspection.
- Any other target — pass `--long-edge <px>`.

## Standard command

```bash
python3 scripts/local_esrgan.py <input> <output> --long-edge 3840 --model plus
```

Choose the extension deliberately:
- `.png` → lossless, best for line art / flat white backgrounds (no ringing).
- `.jpg` → smaller file, `--quality 95`, fine for photographic content.

## Implementation notes (troubleshooting)

- **Tiling**: source is cut into 256 px tiles with 16 px overlap; each tile is inferred
  at 4×, producing 1024 px.
- **Stitching**: accumulate `sum(tile * weight)` and `sum(weight)` in **float32**, then
  divide. Never paste with an 8-bit gradient mask — corner weights multiply below 1 and
  the black canvas shows through as a dark grid (verified failure mode).
- **Memory**: band-wise accumulation keeps one tile-row buffer (~71 MB) plus a uint8
  canvas, so 8K fits in ~400 MB peak on a 3 GB machine.
- **Downsampling**: 4× inference is followed by Lanczos resampling to the target size.
  This is supersampling and is slightly sharper than inferring at the exact scale.
- **Model input names differ**: `plus` expects `image`, `small` expects `input`.
  A mismatch raises `Required inputs (['image']) is missing`.

## Batching and delivery

- Loop over images with identical parameters; deliver each result separately.
- Name outputs `<name>_4k.<ext>` (or `_8k`), place them in the user's project folder.
- Report: source size → output size, which model, elapsed time, and that the output
  is watermark-free.

## Verification

- Read the result back with PIL and assert the exact expected size (2160×3840 for 4K
  from a 2:3 source; 4320×7680 for 8K).
- On tiled output, crop a horizontal band across a seam and inspect visually: no grid,
  no discontinuity. Numerically, seam-band gradient should not exceed a comparable
  content-rich region by much (hair regions are legitimately high-frequency).
- For very large results, thumbnail before viewing — image viewers and `Read` refuse
  oversized files.
