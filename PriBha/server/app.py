"""
PriBha Server — the AI back end for the PriBha web app.

Created by Priyanshu Bhatia.  © 2026 PriBha. All rights reserved.

* Video / image generation: Wan2.1 (https://github.com/Wan-Video/Wan2.1, Apache-2.0)
* AI super-resolution:     Real-ESRGAN weights (BSD-3-Clause) loaded through spandrel

Run:  python app.py            (serves the PriBha website + API on http://0.0.0.0:7860)
"""
from __future__ import annotations

import gc
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# --------------------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parent
WEB_DIR = Path(os.getenv("PRIBHA_WEB", ROOT.parent / "web"))
WAN_DIR = Path(os.getenv("PRIBHA_WAN_DIR", ROOT / "Wan2.1"))
CKPT_ROOT = Path(os.getenv("PRIBHA_CKPT_ROOT", ROOT / "checkpoints"))
WEIGHTS = Path(os.getenv("PRIBHA_WEIGHTS", ROOT / "weights"))
WORK = Path(os.getenv("PRIBHA_WORK", ROOT / "outputs"))
API_KEY = os.getenv("PRIBHA_API_KEY", "")
OFFLOAD = os.getenv("PRIBHA_OFFLOAD", "1") == "1"        # move models to CPU between steps (saves VRAM)
T5_CPU = os.getenv("PRIBHA_T5_CPU", "1") == "1"          # keep the T5 text encoder on CPU (saves VRAM)
TILE = int(os.getenv("PRIBHA_TILE", "384"))              # Real-ESRGAN tile size; lower it if you run out of VRAM
MAX_VIDEO_EDGE = int(os.getenv("PRIBHA_MAX_VIDEO_EDGE", "3840"))
MAX_IMAGE_EDGE = int(os.getenv("PRIBHA_MAX_IMAGE_EDGE", "8192"))
MAX_UPLOAD_MB = int(os.getenv("PRIBHA_MAX_UPLOAD_MB", "1024"))

WORK.mkdir(parents=True, exist_ok=True)

CKPT_DIRS = {
    "t2v-1.3B": os.getenv("PRIBHA_CKPT_T2V_1_3B", "Wan2.1-T2V-1.3B"),
    "t2v-14B": os.getenv("PRIBHA_CKPT_T2V_14B", "Wan2.1-T2V-14B"),
    "t2i-14B": os.getenv("PRIBHA_CKPT_T2V_14B", "Wan2.1-T2V-14B"),   # text-to-image uses the T2V-14B weights
    "i2v-14B": os.getenv("PRIBHA_CKPT_I2V_14B", "Wan2.1-I2V-14B-720P"),
    "flf2v-14B": os.getenv("PRIBHA_CKPT_FLF2V_14B", "Wan2.1-FLF2V-14B-720P"),
}
ESRGAN_FILES = {2: "RealESRGAN_x2plus.pth", 4: "RealESRGAN_x4plus.pth"}
SUPPORTED_SIZES = {   # mirrors wan/configs/__init__.py
    "t2v-14B": ("720*1280", "1280*720", "480*832", "832*480"),
    "t2v-1.3B": ("480*832", "832*480"),
    "i2v-14B": ("720*1280", "1280*720", "480*832", "832*480"),
    "flf2v-14B": ("720*1280", "1280*720", "480*832", "832*480"),
    "t2i-14B": ("720*1280", "1280*720", "480*832", "832*480", "1024*1024"),
}


def ckpt_path(task: str) -> Path:
    return CKPT_ROOT / CKPT_DIRS[task]


# --------------------------------------------------------------------------- jobs
JOBS: dict[str, dict] = {}
Q: "queue.Queue[str]" = queue.Queue()
LOCK = threading.Lock()


def new_job(kind: str, params: dict) -> dict:
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "kind": kind, "status": "queued", "progress": 0.0, "message": "Queued",
           "params": params, "result": None, "created": time.time()}
    with LOCK:
        JOBS[jid] = job
        # forget finished jobs older than 6 hours
        for k in [k for k, j in JOBS.items() if j["status"] in ("done", "error") and time.time() - j["created"] > 21600]:
            JOBS.pop(k, None)
    Q.put(jid)
    return job


def public(job: dict) -> dict:
    out = {k: job[k] for k in ("id", "kind", "status", "progress", "message")}
    if job["status"] == "done" and job["result"]:
        out["result_url"] = f"/api/files/{job['result']}"
    return out


def worker() -> None:
    while True:
        jid = Q.get()
        job = JOBS.get(jid)
        if not job:
            continue
        job.update(status="running", message="Starting…", progress=0.01)
        try:
            if job["kind"] == "generate":
                run_generate(job)
            else:
                run_upscale(job)
            job.update(status="done", progress=1.0, message="Done")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job.update(status="error", message=f"{type(e).__name__}: {e}")
        finally:
            for f in job["params"].get("_inputs", []):
                Path(f).unlink(missing_ok=True)


# --------------------------------------------------------------------------- Wan2.1
_wan = None
_loaded: dict = {"key": None, "obj": None}


def wan_mod():
    """Import Wan2.1 from the cloned repo, with an SDPA fallback when flash-attn is absent."""
    global _wan
    if _wan is not None:
        return _wan
    if str(WAN_DIR) not in sys.path:
        sys.path.insert(0, str(WAN_DIR))
    import wan  # type: ignore
    import wan.modules.attention as A  # type: ignore
    if not (A.FLASH_ATTN_2_AVAILABLE or A.FLASH_ATTN_3_AVAILABLE):
        import wan.modules.clip as C  # type: ignore
        import wan.modules.model as M  # type: ignore

        def _sdpa(q, k, v, *args, version=None, **kw):
            return A.attention(q, k, v, *args, **kw)
        M.flash_attention = _sdpa
        C.flash_attention = _sdpa
        print("[PriBha] flash-attn not installed — using PyTorch attention (slower but works).")
    _wan = wan
    return wan


def free_gpu() -> None:
    _loaded["key"], _loaded["obj"] = None, None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def get_pipeline(task: str):
    if _loaded["key"] == task:
        return _loaded["obj"]
    free_gpu()
    wan = wan_mod()
    from wan.configs import WAN_CONFIGS  # type: ignore
    cfg = WAN_CONFIGS[task]
    path = ckpt_path(task)
    if not path.exists():
        raise RuntimeError(f"Weights for {task} not found at {path}. Run: ./setup.sh {task}")
    cls = {"t2v": wan.WanT2V, "t2i": wan.WanT2V, "i2v": wan.WanI2V, "flf2v": wan.WanFLF2V}[task.split("-")[0]]
    obj = cls(config=cfg, checkpoint_dir=str(path), device_id=0, rank=0, t5_cpu=T5_CPU)
    _loaded["key"], _loaded["obj"] = task, obj
    return obj


def progress_hook(job: dict, lo: float, hi: float):
    """Replace Wan's tqdm so diffusion steps update the job's progress bar."""
    def wrapped(iterable, *a, **k):
        total = len(iterable) if hasattr(iterable, "__len__") else 0
        for i, x in enumerate(iterable):
            if total:
                job["progress"] = lo + (hi - lo) * i / total
                job["message"] = f"Diffusion step {i + 1} of {total}"
            yield x
    wan = wan_mod()
    for name in ("text2video", "image2video", "first_last_frame2video"):
        setattr(getattr(wan, name), "tqdm", wrapped)


def run_generate(job: dict) -> None:
    p = job["params"]
    task = p["task"]
    from PIL import Image
    wan = wan_mod()
    from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, WAN_CONFIGS  # type: ignore
    from wan.utils.utils import cache_image, cache_video  # type: ignore
    cfg = WAN_CONFIGS[task]
    job["message"] = f"Loading {task} (first run takes a few minutes)…"
    pipe = get_pipeline(task)
    progress_hook(job, 0.08, 0.95)
    common = dict(shift=p["shift"], sample_solver=p["solver"], sampling_steps=p["steps"],
                  guide_scale=p["guide_scale"], n_prompt=p["negative_prompt"], seed=p["seed"], offload_model=OFFLOAD)
    kind = task.split("-")[0]
    if kind in ("t2v", "t2i"):
        video = pipe.generate(p["prompt"], size=SIZE_CONFIGS[p["size"]], frame_num=p["frame_num"], **common)
    elif kind == "i2v":
        img = Image.open(p["image"]).convert("RGB")
        video = pipe.generate(p["prompt"], img, max_area=MAX_AREA_CONFIGS[p["size"]], frame_num=p["frame_num"], **common)
    else:
        first = Image.open(p["first"]).convert("RGB")
        last = Image.open(p["last"]).convert("RGB")
        video = pipe.generate(p["prompt"], first, last, max_area=MAX_AREA_CONFIGS[p["size"]], frame_num=p["frame_num"], **common)
    job["message"] = "Saving…"
    if kind == "t2i":
        name = f"{job['id']}.png"
        cache_image(tensor=video.squeeze(1)[None], save_file=str(WORK / name), nrow=1, normalize=True, value_range=(-1, 1))
    else:
        name = f"{job['id']}.mp4"
        cache_video(tensor=video[None], save_file=str(WORK / name), fps=cfg.sample_fps, nrow=1, normalize=True, value_range=(-1, 1))
    job["result"] = name


# --------------------------------------------------------------------------- Real-ESRGAN
_sr: dict = {}


def esrgan(scale: int):
    if scale in _sr:
        return _sr[scale]
    import torch
    from spandrel import ModelLoader
    path = WEIGHTS / ESRGAN_FILES[scale]
    if not path.exists():
        raise RuntimeError(f"Missing {path.name}. Run ./setup.sh to download the Real-ESRGAN weights.")
    desc = ModelLoader().load_from_file(str(path)).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    desc.to(dev)
    half = dev == "cuda" and desc.supports_half
    if half:
        desc.half()
    _sr[scale] = (desc, dev, half)
    return _sr[scale]


def sr_array(model, img):
    """Tiled Real-ESRGAN inference on an RGB uint8 numpy array."""
    import torch
    desc, dev, half = model
    s = desc.scale
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(dev)
    x = x.half() if half else x.float()
    x = x / 255.0
    _, _, h, w = x.shape
    out = torch.empty((1, 3, h * s, w * s), dtype=x.dtype, device=dev)
    pad = 16
    with torch.inference_mode():
        for y0 in range(0, h, TILE):
            for x0 in range(0, w, TILE):
                y1, x1 = min(y0 + TILE, h), min(x0 + TILE, w)
                py0, px0, py1, px1 = max(y0 - pad, 0), max(x0 - pad, 0), min(y1 + pad, h), min(x1 + pad, w)
                t = desc(x[:, :, py0:py1, px0:px1])
                oy, ox = (y0 - py0) * s, (x0 - px0) * s
                out[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = t[:, :, oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s]
    return out.clamp_(0, 1).mul_(255).round_().byte().squeeze(0).permute(1, 2, 0).cpu().numpy()


def fit_edge(img, max_edge: int):
    import cv2
    h, w = img.shape[:2]
    if max(h, w) <= max_edge:
        return img
    r = max_edge / max(h, w)
    w2, h2 = int(round(w * r / 2) * 2), int(round(h * r / 2) * 2)
    return cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA)


def ffmpeg_exe() -> str:
    from shutil import which
    if which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_upscale(job: dict) -> None:
    import cv2
    import numpy as np
    p = job["params"]
    src, scale = p["file"], p["scale"]
    job["message"] = f"Loading Real-ESRGAN ×{scale}…"
    model = esrgan(scale)
    if p["is_video"]:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError("Could not read this video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        enc = None
        name = f"{job['id']}.mp4"
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                up = fit_edge(sr_array(model, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), MAX_VIDEO_EDGE)
                if enc is None:
                    h, w = up.shape[:2]
                    w, h = w - w % 2, h - h % 2
                    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", f"{fps:.4f}", "-i", "-", "-i", src, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
                           "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                           "-shortest", "-movflags", "+faststart", str(WORK / name)]
                    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                enc.stdin.write(np.ascontiguousarray(up[:h, :w]).tobytes())
                i += 1
                job["progress"] = min(0.98, i / n) if n else 0.5
                job["message"] = f"Frame {i}" + (f" of {n}" if n else "")
        finally:
            cap.release()
            if enc:
                enc.stdin.close()
                enc.wait()
        if not enc or enc.returncode:
            raise RuntimeError("Video encoding failed")
    else:
        img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError("Could not read this image")
        alpha = None
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            alpha, img = img[:, :, 3], img[:, :, :3]
        if img.dtype != np.uint8:
            img = (img / 257).astype(np.uint8)
        job["message"] = "Upscaling…"
        job["progress"] = 0.3
        up = sr_array(model, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        up = cv2.cvtColor(fit_edge(up, MAX_IMAGE_EDGE), cv2.COLOR_RGB2BGR)
        if alpha is not None:
            a = cv2.resize(alpha, (up.shape[1], up.shape[0]), interpolation=cv2.INTER_CUBIC)
            up = np.dstack([up, a])
        name = f"{job['id']}.png"
        cv2.imwrite(str(WORK / name), up)
    job["result"] = name


# --------------------------------------------------------------------------- API
app = FastAPI(title="PriBha Server", description="Created by Priyanshu Bhatia. © PriBha. All rights reserved.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def auth(x_pribha_key: str | None = Header(default=None)):
    if API_KEY and x_pribha_key != API_KEY:
        raise HTTPException(401, "Wrong or missing access key")


async def save_upload(up: UploadFile, tag: str) -> str:
    suffix = Path(up.filename or "").suffix.lower()[:8] or ".bin"
    dest = WORK / f"in_{uuid.uuid4().hex[:10]}_{tag}{suffix}"
    size = 0
    with open(dest, "wb") as f:
        while chunk := await up.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB << 20:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
            f.write(chunk)
    return str(dest)


@app.get("/api/health")
def health():
    gpu, cuda = None, False
    try:
        import torch
        cuda = torch.cuda.is_available()
        if cuda:
            gpu = f"{torch.cuda.get_device_name(0)} · {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB"
    except Exception:  # noqa: BLE001
        pass
    return {"name": "PriBha Server", "version": "1.0", "creator": "Priyanshu Bhatia", "cuda": cuda, "gpu": gpu,
            "wan_repo": (WAN_DIR / "wan").exists(), "auth": bool(API_KEY),
            "models": {t: ckpt_path(t).exists() for t in CKPT_DIRS},
            "upscaler": {str(s): (WEIGHTS / f).exists() for s, f in ESRGAN_FILES.items()},
            "queue": Q.qsize()}


@app.post("/api/generate", dependencies=[Depends(auth)])
async def generate(task: str = Form(...), prompt: str = Form(...), negative_prompt: str = Form(""),
                   size: str = Form("832*480"), frame_num: int = Form(81), steps: int = Form(50),
                   guide_scale: float = Form(5.0), shift: float = Form(5.0), seed: int = Form(-1),
                   solver: str = Form("unipc"), image: UploadFile | None = File(None),
                   first: UploadFile | None = File(None), last: UploadFile | None = File(None)):
    if task not in CKPT_DIRS:
        raise HTTPException(400, f"Unknown task {task}")
    if size not in SUPPORTED_SIZES[task]:
        raise HTTPException(400, f"{task} supports sizes {', '.join(SUPPORTED_SIZES[task])}")
    if not prompt.strip():
        raise HTTPException(400, "Prompt is empty")
    if task == "t2i-14B":
        frame_num = 1
    elif frame_num < 5 or (frame_num - 1) % 4:
        raise HTTPException(400, "Frames must be 4n+1 (e.g. 17, 33, 49, 65, 81)")
    if solver not in ("unipc", "dpm++"):
        raise HTTPException(400, "Solver must be unipc or dpm++")
    if not ckpt_path(task).exists():
        raise HTTPException(400, f"Weights for {task} are not downloaded. Run ./setup.sh {task}")
    params = dict(task=task, prompt=prompt[:2000], negative_prompt=negative_prompt[:2000], size=size,
                  frame_num=frame_num, steps=max(4, min(100, steps)), guide_scale=guide_scale, shift=shift,
                  seed=seed, solver=solver, _inputs=[])
    need = {"i2v-14B": ["image"], "flf2v-14B": ["first", "last"]}.get(task, [])
    files = {"image": image, "first": first, "last": last}
    for k in need:
        if files[k] is None:
            raise HTTPException(400, f"{task} needs the '{k}' image")
        params[k] = await save_upload(files[k], k)
        params["_inputs"].append(params[k])
    job = new_job("generate", params)
    return {"job_id": job["id"], "position": Q.qsize()}


@app.post("/api/upscale", dependencies=[Depends(auth)])
async def upscale(file: UploadFile = File(...), scale: int = Form(4)):
    if scale not in ESRGAN_FILES:
        raise HTTPException(400, "Scale must be 2 or 4")
    path = await save_upload(file, "sr")
    is_video = (file.content_type or "").startswith("video") or Path(path).suffix in (".mp4", ".mov", ".webm", ".mkv", ".avi")
    job = new_job("upscale", {"file": path, "scale": scale, "is_video": is_video, "_inputs": [path]})
    return {"job_id": job["id"], "position": Q.qsize()}


@app.get("/api/jobs/{jid}", dependencies=[Depends(auth)])
def job_status(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "No such job")
    return public(job)


@app.get("/api/files/{name}", dependencies=[Depends(auth)])
def files(name: str):
    if not re.fullmatch(r"[a-f0-9]{12}\.(mp4|png)", name):
        raise HTTPException(404, "Not found")
    path = WORK / name
    if not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="video/mp4" if name.endswith("mp4") else "image/png")


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

threading.Thread(target=worker, daemon=True).start()

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "7860"))
    print(f"\n  PriBha Server — created by Priyanshu Bhatia\n  Open http://localhost:{port}\n")
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=port)
