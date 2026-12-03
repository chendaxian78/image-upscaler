#!/usr/bin/env python3
"""Local Real-ESRGAN upscaler — tiled CPU inference with seam-free band stitching.

No cloud service is called, so the output carries no watermark. The image never
leaves the machine.

Usage:
    python3 local_esrgan.py SRC DST [--long-edge 3840] [--model plus|small]

Models are downloaded on first use into $ESRGAN_MODEL_DIR
(default: ~/.cache/esrgan-models).
"""
import argparse
import os
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    sys.exit('onnxruntime is required: pip install onnxruntime numpy pillow')

SCALE = 4

MODEL_DIR = os.environ.get('ESRGAN_MODEL_DIR', os.path.expanduser('~/.cache/esrgan-models'))
MODELS = {
    'plus': {
        'file': 'realesr-x4plus.onnx',
        'input': 'image',
        'url': 'https://huggingface.co/crustythesockk/RealESRGAN-x4plus-dynamic/resolve/main/Real-ESRGAN-x4plus.onnx',
        'note': 'RRDB big model, ~67MB, best quality',
    },
    'small': {
        'file': 'realesr-x4v3.onnx',
        'input': 'input',
        'url': 'https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx',
        'note': 'SRVGG compact model, ~5MB, ~10x faster',
    },
}


def ensure_model(name):
    """Return local model path, downloading it if missing."""
    spec = MODELS[name]
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, spec['file'])
    if os.path.exists(path):
        return path
    print(f'[model] downloading {name} -> {path}', flush=True)
    tmp = path + '.part'
    urllib.request.urlretrieve(spec['url'], tmp)
    os.replace(tmp, path)
    print(f'[model] done {os.path.getsize(path)/1024/1024:.1f} MB', flush=True)
    return path


def _tile_starts(total, tile, step):
    starts = list(range(0, max(total - tile, 0) + 1, step))
    if starts[-1] + tile < total:
        starts.append(total - tile)
    return starts


def upscale(src, dst, target_long=3840, model='plus', tile=256, overlap=16,
            quality=95, verbose=True):
    """Upscale `src` to an image whose long edge is `target_long`, save to `dst`."""
    path = ensure_model(model)
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    input_name = MODELS[model]['input']

    im = Image.open(src).convert('RGB')
    W, H = im.size
    step = tile - overlap
    xs = _tile_starts(W, tile, step)
    ys = _tile_starts(H, tile, step)

    OW, OH = W * SCALE, H * SCALE
    om = overlap * SCALE                      # overlap in output pixels
    canvas = np.zeros((OH, OW, 3), np.uint8)  # output buffer, uint8 keeps RAM low
    ramp = np.linspace(0, 1, om, dtype=np.float32)

    total = len(xs) * len(ys)
    print(f'[info] {W}x{H} -> {OW}x{OH} model={model} tiles={len(xs)}x{len(ys)}={total}', flush=True)
    t0 = time.time()
    n = 0

    for j, sy in enumerate(ys):
        # --- infer every tile of this band ---
        blocks = []
        for i, sx in enumerate(xs):
            cw, ch = min(tile, W - sx), min(tile, H - sy)
            arr = np.asarray(im.crop((sx, sy, sx + cw, sy + ch))).astype(np.float32) / 255.0
            out = sess.run(None, {input_name: arr.transpose(2, 0, 1)[None]})[0][0]
            blocks.append((sx * SCALE, np.clip(out.transpose(1, 2, 0), 0, 1)))
            n += 1
            if verbose and (n % 10 == 0 or n == total):
                elapsed = time.time() - t0
                eta = elapsed * total / max(n, 1)
                print(f'  {n}/{total} tiles {elapsed:.0f}s ETA {eta/60:.1f} min', flush=True)

        # --- stitch band with float32 accumulation + weight normalisation ---
        # 8-bit mask pasting leaves dark grid lines because corner weights fade
        # below 1 and the black canvas shows through. Accumulate instead.
        y0 = sy * SCALE
        bh = min(tile * SCALE, OH - y0)
        FB = np.zeros((bh, OW, 3), np.float32)
        WB = np.zeros((bh, OW), np.float32)

        for i, (ox, o) in enumerate(blocks):
            h, w = o.shape[:2]
            x1 = ox + w
            wgt = np.ones((h, w), np.float32)
            if i > 0:
                wgt[:, :om] *= ramp[None, :]
            if x1 < OW:
                wgt[:, -om:] *= ramp[::-1][None, :]
            if j > 0:
                wgt[:om, :] *= ramp[:, None]
            if y0 + h < OH:
                wgt[-om:, :] *= ramp[::-1][:, None]
            FB[:h, ox:x1] += o * wgt[..., None]
            WB[:h, ox:x1] += wgt

        WB[WB < 1e-6] = 1.0
        FB /= WB[..., None]
        # overlap halves: each band owns half of the shared strip
        top = om // 2 if j > 0 else 0
        bot = bh - (om // 2 if j < len(ys) - 1 else 0)
        canvas[y0 + top:y0 + bot] = (FB[top:bot] * 255).round().astype(np.uint8)

    out_img = Image.fromarray(canvas)
    del canvas

    # 4x inference then LANCZOS downsample == supersampling, sharper than direct scale
    if OW >= OH:
        tw, th = target_long, round(OH * target_long / OW)
    else:
        th, tw = target_long, round(OW * target_long / OH)
    if (tw, th) != (OW, OH):
        out_img = out_img.resize((tw, th), Image.LANCZOS)

    ext = os.path.splitext(dst)[1].lower()
    if ext in ('.jpg', '.jpeg'):
        out_img.save(dst, quality=quality, subsampling=0)
    else:
        out_img.save(dst)
    print(f'[done] {dst} {out_img.size} {os.path.getsize(dst)/1024/1024:.1f}MB '
          f'{time.time()-t0:.0f}s', flush=True)
    return out_img.size


def main():
    ap = argparse.ArgumentParser(description='Local Real-ESRGAN upscaler (no watermark)')
    ap.add_argument('src', help='input image')
    ap.add_argument('dst', help='output image (.png for lossless, .jpg for smaller)')
    ap.add_argument('--long-edge', type=int, default=3840,
                    help='target long edge in px (default 3840 = 4K; 7680 = 8K)')
    ap.add_argument('--model', default='plus', choices=['plus', 'small'],
                    help='plus = best quality (~67MB); small = fast (~5MB)')
    ap.add_argument('--tile', type=int, default=256, help='inference tile size in px')
    ap.add_argument('--overlap', type=int, default=16, help='tile overlap in px')
    ap.add_argument('--quality', type=int, default=95, help='JPEG quality (ignored for PNG)')
    a = ap.parse_args()
    upscale(a.src, a.dst, a.long_edge, a.model, a.tile, a.overlap, a.quality)


if __name__ == '__main__':
    main()
