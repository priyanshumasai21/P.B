# PriBha — Image & Video Enhancer

**Created by Priyanshu Bhatia. © 2026 PriBha. All rights reserved.**

PriBha upscales and enhances images and videos up to 8K, and adds AI video generation with Wan2.1.

```
PriBha/
├── web/        the website (one page + installable-app files). Works on its own in any browser.
├── server/     PriBha Server: Wan2.1 video generation + Real-ESRGAN AI upscaling (needs an NVIDIA GPU)
├── desktop/    Windows / Mac / Linux app (Electron)
├── mobile/     Android / iOS app (Capacitor)
├── .github/    cloud build: website on GitHub Pages + all apps (see GET-THE-APPS.md)
├── NOTICE.md   open-source components and their licences
└── LICENSE.txt
```

## 1. Just the website (no GPU needed)

Open `web/index.html` through any web server, for example:

```bash
cd web && python3 -m http.server 8000      # then open http://localhost:8000
```

Or upload the `web/` folder to any static host (GitHub Pages, Netlify, Vercel, Firebase Hosting).
On phone or desktop, use **Install app** in the header (or the browser's "Add to Home screen") to install it as an app.

What runs in the browser (on your graphics card via WebGL 2, files never leave the device):

- Upscale 1×–8×, or fit to Full HD / 2K / 4K / 8K (images up to 7680 px, videos up to 4K)
- Edge-preserving denoise, contrast-adaptive sharpening, clarity (local contrast), auto enhance
- Exposure, contrast, highlights, shadows, saturation, vibrance, warmth, tint, vignette, fade, black & white
- 10 looks: Natural, Ultra HD, HDR, Vivid, Portrait, Cinematic, Old photo fix, Mono, Vintage, Cool
- Live before/after divider, 100 % zoom, rotate, flip, undo, reset, apply-to-all
- Export PNG / JPEG / WebP, batch export as ZIP
- Video: enhance and render a clip at up to 4K with its audio, save any frame as PNG

## 2. Full PriBha with AI (PriBha Server)

Needs Linux (or Windows with WSL2), Python 3.10+, an NVIDIA GPU and ~30 GB free disk.

```bash
cd server
./setup.sh                 # PyTorch, Wan2.1 code, Real-ESRGAN, Wan2.1 T2V-1.3B weights
source .venv/bin/activate
python app.py              # open http://localhost:7860
```

The server hosts the website too, so AI Studio switches on automatically.

| Feature | Model | GPU memory |
|---|---|---|
| AI upscale ×2 / ×4 (images and videos) | Real-ESRGAN | 4 GB+ |
| Text → Video 480p | Wan2.1 T2V-1.3B | ~8 GB |
| Text → Video 720p, Text → Image | Wan2.1 T2V-14B (`./setup.sh t2v-14B`) | 24–80 GB |
| Image → Video | Wan2.1 I2V-14B-720P (`./setup.sh i2v-14B`) | 24–80 GB |
| First + last frame → Video | Wan2.1 FLF2V-14B-720P (`./setup.sh flf2v-14B`) | 24–80 GB |

The 14B models run on one GPU with `PRIBHA_OFFLOAD=1` and `PRIBHA_T5_CPU=1` (the defaults) but are slow; an 80 GB card is recommended.

**No GPU?** Use Google Colab: zip this folder as `PriBha.zip`, open `server/PriBha_Colab.ipynb` in Colab, choose a T4 GPU and run all cells. It prints a public link to your own PriBha.

### Server settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` / `HOST` | 7860 / 0.0.0.0 | Where the server listens |
| `PRIBHA_API_KEY` | empty | Set a password; the app asks for it under AI Studio → Server connection. **Set this before exposing the server to the internet.** |
| `PRIBHA_CKPT_ROOT` | `server/checkpoints` | Folder holding the Wan2.1 weight folders |
| `PRIBHA_WAN_DIR` | `server/Wan2.1` | Wan2.1 code checkout |
| `PRIBHA_OFFLOAD` / `PRIBHA_T5_CPU` | 1 / 1 | Memory savers for Wan2.1 |
| `PRIBHA_TILE` | 384 | Real-ESRGAN tile size — lower it if you run out of GPU memory |
| `PRIBHA_MAX_VIDEO_EDGE` | 3840 | Longest edge of AI-upscaled video |

### API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | — | GPU, which models are installed |
| POST | `/api/generate` | form: `task` (`t2v-1.3B`, `t2v-14B`, `i2v-14B`, `flf2v-14B`, `t2i-14B`), `prompt`, `negative_prompt`, `size`, `frame_num` (4n+1), `steps`, `guide_scale`, `shift`, `seed`, `solver`, files `image` / `first` / `last` | `{job_id}` |
| POST | `/api/upscale` | form: `file`, `scale` (2 or 4) | `{job_id}` |
| GET | `/api/jobs/{id}` | — | `status`, `progress`, `message`, `result_url` |
| GET | `/api/files/{name}` | — | the MP4 or PNG |

Send header `X-PriBha-Key` when `PRIBHA_API_KEY` is set.

## 3. Apps (Android, Windows, Mac, Linux, iPhone)

See **GET-THE-APPS.md**. Push this folder to GitHub and the included workflow publishes the website and builds the Android APK and desktop installers automatically.

## How it relates to Wan2.1

PriBha Server imports the official Wan2.1 code (`wan.WanT2V`, `wan.WanI2V`, `wan.WanFLF2V`) exactly as its `generate.py` does — same tasks, sizes, frame counts, sampling steps, guidance, shift and solvers — and wraps it in a job queue with live progress. If `flash-attn` is not installed it swaps in PyTorch attention so it still runs. Wan2.1 is not modified or redistributed; `setup.sh` downloads it from its official repository.
