# image-upscaler

**Local AI image upscaling on CPU. No watermark, no API key, no image upload.**

A small, dependency-light CLI that runs [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
via ONNX Runtime entirely on your own machine. Because nothing is sent to a hosted
service, the output carries **no "AI-generated" overlay** — and the picture never
leaves your disk.

Built for the case where you want a clean 4K upscale of your own artwork, character
sheet or portrait, and a cloud upscaler's mandatory watermark gets in the way.

---

## Why this exists

Most hosted upscalers stamp a visible "AI generated" label on every result (in some
jurisdictions that label is legally required, and the API has no switch to disable
it). That is fine for publishing, annoying for local use. Local inference sidesteps
the whole question: the service never sees the image, so there is no labelling step.

| | This tool (local) | Hosted super-resolution API |
|---|---|---|
| Watermark | **none** | usually forced, not configurable |
| Image leaves device | no | yes |
| Cost | free | per call |
| Speed on 2-core CPU | ~1 min (small model) / ~12 min (plus model), 1440×2560 → 4K | ~1 min |
| Peak RAM | < 400 MB | n/a |

---

## Install

```bash
pip install onnxruntime numpy pillow
```

Python 3.9+. No GPU required; CPU execution provider is the default.
On first run the script downloads the model weights (~67 MB for `plus`, ~5 MB for
`small`) into `~/.cache/esrgan-models/`. Override with `ESRGAN_MODEL_DIR`.

---

## Usage

```bash
# 4K (default): long edge 3840
python3 scripts/local_esrgan.py input.png output.png

# 8K: long edge 7680
python3 scripts/local_esrgan.py input.png output.png --long-edge 7680

# Fast preview with the compact model (~10x faster, slightly less detail)
python3 scripts/local_esrgan.py input.png preview.jpg --model small

# Lossless output: use .png; smaller files: use .jpg
python3 scripts/local_esrgan.py photo.jpg photo_4k.jpg --quality 95
```

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--long-edge` | `3840` | target long edge in px (3840 = 4K, 7680 = 8K) |
| `--model` | `plus` | `plus` = RRDB big model, best quality; `small` = SRVGG compact, ~10x faster |
| `--tile` | `256` | inference tile size (lower it if you hit OOM) |
| `--overlap` | `16` | tile overlap in source px |
| `--quality` | `95` | JPEG quality (ignored for PNG) |

Output keeps the input aspect ratio. 4x inference is followed by a Lanczos
downsample to the target size — i.e. supersampling, which comes out slightly
sharper than inferring at the exact target scale.

---

## Measured performance

Single image, 1440×2560 source, 2 vCPU / 3 GB RAM, `--tile 256`:

| Model | Tiles | Time | Output | Peak RAM |
|---|---|---|---|---|
| `small` (x4v3) | 66 | ~56 s | 2160×3840 | ~250 MB |
| `plus` (x4plus) | 66 | ~12.2 min | 2160×3840 | ~380 MB |

Bigger sources scale roughly with pixel count. A 2-core box is the floor; 8 cores
cut the `plus` run to a couple of minutes.

---

## How the tiling works (and why)

Sources larger than 2048 px, or large output sizes, cannot be fed to the network in
one piece on a small machine, so the image is processed in overlapping tiles and
stitched back together.

Two things matter:

1. **Stitch in float32, then normalise.**
   Pasting tiles with an 8-bit gradient mask looks correct in theory but produces a
   visible dark grid: at the corners two ramps multiply below 1, and the black canvas
   shows through. Accumulating `sum(tile*weight)` and `sum(weight)` in float32, then
   dividing, removes the artefact completely.

2. **Process one band of tiles at a time.**
   A full float32 buffer for a 4x output would be ~700 MB for a 1440×2560 source.
   Band-wise accumulation needs one tile-row buffer (~71 MB), so 8K works on a
   3 GB machine.

Both are implemented in `upscale()`; see the comments there.

---

## Limitations (read before trusting the output)

- **Generic models.** Real-ESRGAN is trained on real-world photos; it does well on
  portraits, textures and line art, but it is not a face-restoration model. Heavily
  compressed or blurred sources can pick up invented texture.
- **Text.** Small text in images may be sharpened into nonsense. Don't use it to
  recover scans of documents.
- **No face-specific pass.** For very degraded faces, dedicated restoration models
  (GFPGAN / CodeFormer) do better; they are not bundled here.
- **CPU only by design.** Wire the CUDA execution provider if you have a GPU — the
  code path is identical, only the ORT provider list changes.

---

## Repo layout

```
scripts/local_esrgan.py    # the upscaler (local, no watermark)
SKILL.md                   # agent-facing instructions (Claude Code / Codex / any LLM agent)
agents/doubao.yaml         # optional manifest for the Doubao skill runtime
requirements.txt
LICENSE
```

---

## Using it as an agent skill

`SKILL.md` describes the tool for an LLM agent: when to pick which model, how to
verify output size and seams, and how to report results. Drop the folder into a
skill directory (`~/.claude/skills/`, `~/.codex/skills/`, etc.) and the agent can
invoke it directly.

---

## License

- **Code in this repo:** MIT — see [LICENSE](LICENSE).
- **Model weights:** Real-ESRGAN, BSD-3-Clause, © Xintao Wang. Weights are downloaded
  at runtime from community ONNX conversions of the official checkpoints; they are
  not redistributed here.
- **AI-content labelling.** Outputs contain no label. If you publish AI-upscaled
  imagery where local law or platform rules require disclosure, that obligation
  remains yours.

## Credits

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) — Xintao Wang et al.
- ONNX conversions: [crustythesockk/RealESRGAN-x4plus-dynamic](https://huggingface.co/crustythesockk/RealESRGAN-x4plus-dynamic),
  [vlad-grig/realesr-general-x4v3-onnx](https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx)
- Inference: [ONNX Runtime](https://onnxruntime.ai/)
