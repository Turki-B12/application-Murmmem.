"""
مرمّم — FastAPI Backend v2.0
AI Pipeline: GFPGAN + Real-ESRGAN + Smart Detection
"""
import os, sys, io, time, base64, uuid, logging, threading, queue
from pathlib import Path
from typing import Optional

import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger("morammem")

app = FastAPI(title="مرمّم API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Serve frontend static files ────────────────────────────────────────────────
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
def serve_frontend():
    index = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index):
        return FileResponse(index)
    return {"message": "مرمّم API — Frontend not found. Place index.html in ./frontend/"}



MODELS_DIR = Path(os.environ.get("MODELS_DIR", "./models"))
MODELS_DIR.mkdir(parents=True, exist_ok=True)
_models: dict = {}

# ── Download helpers ─────────────────────────────────────────────────────────
DOWNLOAD_URLS = {
    "GFPGANv1.4.pth": [
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
    ],
    "RealESRGAN_x4plus.pth": [
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    ],
    "detection_Resnet50_Final.pth": [
        "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
    ],
    "parsing_parsenet.pth": [
        "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
    ],
}

def download_model(name: str) -> Optional[Path]:
    dest = MODELS_DIR / name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        log.info(f"✅ {name} cached ({dest.stat().st_size//1024//1024}MB)")
        return dest
    import urllib.request
    for url in DOWNLOAD_URLS.get(name, []):
        log.info(f"⬇️  {name} ← {url[:60]}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            dest.write_bytes(data)
            log.info(f"✅ {name} saved ({len(data)//1024//1024}MB)")
            return dest
        except Exception as e:
            log.warning(f"   ❌ {e}")
    return None

# ── Model loaders ─────────────────────────────────────────────────────────────
def get_gfpgan(upscale: int = 2):
    """GFPGANer with Real-ESRGAN attached as the background upsampler, so the
    faces are restored and the background is upscaled in a single, seamlessly
    blended pass (the officially recommended GFPGAN + Real-ESRGAN combo) —
    instead of two separate passes that double-resample the image."""
    key = f"gfpgan_{upscale}"
    if key in _models:
        return _models[key]
    try:
        from gfpgan import GFPGANer
        download_model("detection_Resnet50_Final.pth")
        download_model("parsing_parsenet.pth")
        mp = download_model("GFPGANv1.4.pth")
        if not mp:
            return None
        m = GFPGANer(model_path=str(mp), upscale=upscale, arch="clean",
                     channel_multiplier=2,
                     bg_upsampler=get_realesrgan() if upscale > 1 else None)
        _models[key] = m
        log.info(f"✅ GFPGAN ready (upscale={upscale}, bg_upsampler={'on' if upscale > 1 else 'off'})")
        return m
    except Exception as e:
        log.error(f"GFPGAN load: {e}")
        return None

def get_realesrgan():
    if "realesrgan" in _models:
        return _models["realesrgan"]
    try:
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        mp = download_model("RealESRGAN_x4plus.pth")
        if not mp:
            return None
        net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                      num_block=23, num_grow_ch=32, scale=4)
        m = RealESRGANer(scale=4, model_path=str(mp), model=net,
                         tile=512, tile_pad=10, pre_pad=0, half=False)
        _models["realesrgan"] = m
        log.info("✅ Real-ESRGAN ready")
        return m
    except Exception as e:
        log.error(f"Real-ESRGAN load: {e}")
        return None

# ── Image analysis ─────────────────────────────────────────────────────────────
def analyze_image(img: np.ndarray) -> dict:
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(img.astype(np.float32))
    channel_diff = float(np.std(r-g) + np.std(g-b) + np.std(r-b))
    is_bw = channel_diff < 15.0
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    noise = float(np.std(gray.astype(float) - blurred.astype(float)))
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.1, 3, minSize=(30,30))
    has_face = len(faces) > 0
    face_count = int(len(faces))
    warm_cast = float(r.mean() - b.mean()) > 20
    is_old_family = warm_cast and lap_var < 200 and face_count >= 2
    is_lowres = (W * H) < (800 * 600)
    return {
        "has_face": has_face, "face_count": face_count,
        "is_bw": is_bw, "is_lowres": is_lowres,
        "is_old_family": is_old_family,
        "noise_level": round(noise, 2),
        "blur_level": round(lap_var, 1),
        "size": [W, H],
    }

def select_pipeline(info: dict) -> str:
    if info["is_bw"]:         return "bw"
    if info["is_old_family"]: return "old_family"
    if info["has_face"]:      return "face"
    if info["is_lowres"]:     return "lowres"
    return "general"

# ── Processing blocks ──────────────────────────────────────────────────────────
def denoise(img: np.ndarray, s: int = 7) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(img, None, s, s, 7, 21)

def remove_scratches(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY)
    _, dark   = cv2.threshold(gray, 10,  255, cv2.THRESH_BINARY_INV)
    mask = cv2.dilate(cv2.bitwise_or(bright, dark),
                      cv2.getStructuringElement(cv2.MORPH_RECT,(2,2)), iterations=1)
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA) if mask.sum() > 0 else img

def white_balance(img: np.ndarray, strength: float = 0.80) -> np.ndarray:
    f = img.astype(np.float32)
    b, g, r = cv2.split(f)
    w = (r.mean() + g.mean() + b.mean()) / 3.0
    r = np.clip(r*(1+strength*(w/max(r.mean(),1)-1)), 0, 255)
    g = np.clip(g*(1+strength*(w/max(g.mean(),1)-1)), 0, 255)
    b = np.clip(b*(1+strength*(w/max(b.mean(),1)-1)), 0, 255)
    return cv2.merge([b,g,r]).astype(np.uint8)

def clahe_enhance(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8)).apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)

def sharpen(img: np.ndarray, amount: float = 0.5) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0,0), sigmaX=1.5)
    return cv2.addWeighted(img, 1+amount, blur, -amount, 0)

def sepia_colorize(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.stack([
        np.clip(gray*0.72, 0, 255),
        np.clip(gray*0.85, 0, 255),
        np.clip(gray*1.00, 0, 255),
    ], axis=2).astype(np.uint8)

def run_gfpgan(img: np.ndarray, fidelity: float = 0.65, upscale: int = 2) -> np.ndarray:
    m = get_gfpgan(upscale)
    if m is None:
        H, W = img.shape[:2]
        return cv2.resize(img, (W*upscale, H*upscale), interpolation=cv2.INTER_LANCZOS4)
    try:
        _, _, out = m.enhance(img, has_aligned=False, only_center_face=False,
                              paste_back=True, weight=fidelity)
        return out if out is not None else img
    except Exception as e:
        log.error(f"GFPGAN enhance: {e}"); return img

def run_realesrgan(img: np.ndarray, outscale: int = 2) -> np.ndarray:
    m = get_realesrgan()
    if m is None:
        H, W = img.shape[:2]
        return cv2.resize(img, (W*outscale, H*outscale), interpolation=cv2.INTER_LANCZOS4)
    try:
        out, _ = m.enhance(img, outscale=outscale)
        return out if out is not None else img
    except Exception as e:
        log.error(f"Real-ESRGAN: {e}")
        H, W = img.shape[:2]
        return cv2.resize(img, (W*outscale, H*outscale), interpolation=cv2.INTER_LANCZOS4)

# ── Pipelines ──────────────────────────────────────────────────────────────────
def adaptive_denoise(img: np.ndarray, info: dict, cap: int = 6) -> np.ndarray:
    """Denoise only when noise was actually detected, and gently: aggressive
    pre-denoising destroys the detail GFPGAN needs for a clean restoration."""
    s = int(round(info.get("noise_level", 0) / 2))
    if s < 3:
        return img
    return denoise(img, min(cap, s))

def pipeline_face(img, cfg):
    log.info("🎯 FACE pipeline")
    info = cfg.get("info") or {}
    img = adaptive_denoise(img, info, cap=6)
    img = remove_scratches(img)
    img = white_balance(img, 0.60)
    # Single pass: face restoration + background upscale, blended together.
    img = run_gfpgan(img, cfg.get("fidelity", 0.65), cfg.get("upscale", 2))
    img = clahe_enhance(img)
    img = sharpen(img, 0.35)
    return img

def pipeline_old_family(img, cfg):
    log.info("🎯 OLD_FAMILY pipeline")
    info = cfg.get("info") or {}
    img = adaptive_denoise(img, info, cap=9)
    img = remove_scratches(img)
    img = white_balance(img, 0.80)
    img = clahe_enhance(img)
    img = run_gfpgan(img, cfg.get("fidelity", 0.55), cfg.get("upscale", 2))
    img = sharpen(img, 0.30)
    return img

def pipeline_bw(img, cfg):
    log.info("🎯 BW pipeline")
    info = cfg.get("info") or {}
    img = adaptive_denoise(img, info, cap=8)
    img = remove_scratches(img)
    # Restore the (detail-rich) scan first, then tint the restored result —
    # tinting first would flatten the tones the model restores from.
    img = run_gfpgan(img, cfg.get("fidelity", 0.65), cfg.get("upscale", 2))
    img = sepia_colorize(img)
    img = clahe_enhance(img)
    img = sharpen(img, 0.35)
    return img

def pipeline_lowres(img, cfg):
    log.info("🎯 LOWRES pipeline")
    # Upscale straight away — denoising tiny images destroys real detail.
    img = run_realesrgan(img, cfg.get("upscale", 4))
    img = clahe_enhance(img)
    img = sharpen(img, 0.40)
    return img

def pipeline_general(img, cfg):
    log.info("🎯 GENERAL pipeline")
    info = cfg.get("info") or {}
    img = adaptive_denoise(img, info, cap=5)
    img = remove_scratches(img)
    img = white_balance(img, 0.55)
    img = run_gfpgan(img, cfg.get("fidelity", 0.65), cfg.get("upscale", 2))
    img = clahe_enhance(img)
    img = sharpen(img, 0.35)
    return img

PIPELINES = {
    "face": pipeline_face, "old_family": pipeline_old_family,
    "bw": pipeline_bw, "lowres": pipeline_lowres, "general": pipeline_general,
}

def smart_compress(img: np.ndarray, fmt: str = "webp", quality: int = 92) -> bytes:
    if fmt == "webp":
        _, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, quality])
    elif fmt == "png":
        _, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    else:
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality,
                                            cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    return buf.tobytes()

# ── Job queue ──────────────────────────────────────────────────────────────────
job_queue: queue.Queue = queue.Queue()
job_results: dict = {}

def worker():
    while True:
        job = job_queue.get()
        if job is None: break
        jid = job["id"]
        job_results[jid] = {"status": "processing", "progress": 5}
        try:
            result = _run(job["img_bytes"], job["cfg"])
            job_results[jid] = {"status": "done", "progress": 100, **result}
        except Exception as e:
            job_results[jid] = {"status": "error", "error": str(e)}
        finally:
            job_queue.task_done()

threading.Thread(target=worker, daemon=True).start()

def _run(img_bytes: bytes, cfg: dict) -> dict:
    t0 = time.time()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None: raise ValueError("Cannot decode image")
    H, W = img.shape[:2]
    info = analyze_image(img)
    cfg["info"] = info
    pipeline_key = cfg.get("pipeline") or select_pipeline(info)
    fn = PIPELINES.get(pipeline_key, pipeline_general)
    result = fn(img, cfg)
    fmt = cfg.get("format", "webp")
    out_bytes = smart_compress(result, fmt=fmt, quality=cfg.get("quality", 95))
    b64 = base64.b64encode(out_bytes).decode()
    oH, oW = result.shape[:2]
    elapsed = round(time.time()-t0, 1)
    mime = {"webp":"image/webp","png":"image/png"}.get(fmt,"image/jpeg")
    return {
        "image": f"data:{mime};base64,{b64}",
        "elapsed": elapsed, "pipeline": pipeline_key,
        "info": info, "output_size": [oW, oH], "format": fmt,
    }

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status":"ok","queue":job_queue.qsize(),"models":list(_models.keys())}

@app.post("/enhance")
async def enhance(
    file: UploadFile = File(...),
    upscale: int = Form(2),
    fidelity: float = Form(0.75),
    pipeline: str = Form("auto"),
    format: str = Form("webp"),
    quality: int = Form(92),
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    img_bytes = await file.read()
    if len(img_bytes) > 20*1024*1024:
        raise HTTPException(413, "Image too large (max 20MB)")
    cfg = {
        "upscale": max(1,min(4,upscale)),
        "fidelity": max(0.1,min(1.0,fidelity)),
        "pipeline": None if pipeline=="auto" else pipeline,
        "format": format if format in ("webp","png","jpeg") else "webp",
        "quality": max(70,min(100,quality)),
    }
    try:
        result = _run(img_bytes, cfg)
        return JSONResponse({"success":True,**result})
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/enhance/async")
async def enhance_async(
    file: UploadFile = File(...),
    upscale: int = Form(2),
    fidelity: float = Form(0.75),
    pipeline: str = Form("auto"),
    format: str = Form("webp"),
    quality: int = Form(92),
):
    img_bytes = await file.read()
    cfg = {
        "upscale": max(1,min(4,upscale)),
        "fidelity": max(0.1,min(1.0,fidelity)),
        "pipeline": None if pipeline=="auto" else pipeline,
        "format": format if format in ("webp","png","jpeg") else "webp",
        "quality": max(70,min(100,quality)),
    }
    jid = str(uuid.uuid4())
    job_results[jid] = {"status":"queued","progress":0,"queue_position":job_queue.qsize()+1}
    job_queue.put({"id":jid,"img_bytes":img_bytes,"cfg":cfg})
    return JSONResponse({"success":True,"job_id":jid,"queue_position":job_queue.qsize()})

@app.get("/status/{job_id}")
def job_status(job_id: str):
    r = job_results.get(job_id)
    if r is None: raise HTTPException(404,"Job not found")
    return JSONResponse(r)

@app.post("/analyze")
async def analyze_only(file: UploadFile = File(...)):
    img_bytes = await file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None: raise HTTPException(400,"Cannot decode image")
    info = analyze_image(img)
    return JSONResponse({"info":info,"recommended_pipeline":select_pipeline(info)})

if __name__ == "__main__":
    import uvicorn
    print("\n🚀 مرمّم API يعمل على: http://localhost:8080")
    print("📖 Docs: http://localhost:8080/docs\n")
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=False, workers=1)

# ── Payment endpoint ────────────────────────────────────────────────────────
from pydantic import BaseModel

class PaymentRequest(BaseModel):
    plan: str
    gateway: str
    name: str
    email: str
    amount: float
    currency: str = "SAR"
    yearly: bool = False

@app.post("/create-payment")
async def create_payment(req: PaymentRequest):
    """
    ═══════════════════════════════════════════════════
    Moyasar Integration:
      POST https://api.moyasar.com/v1/payments
      Headers: Authorization: Basic base64(sk_live_...)
      Body: { amount: req.amount*100, currency:'SAR',
              description: req.plan, callback_url: '...' }

    Tap Payments Integration:
      POST https://api.tap.company/v2/charges
      Headers: Authorization: Bearer sk_live_...
      Body: { amount, currency, customer: {email, first_name},
              redirect: {url: callback_url} }
    ═══════════════════════════════════════════════════
    """
    import os

    MOYASAR_KEY = os.getenv("MOYASAR_SECRET_KEY", "")
    TAP_KEY     = os.getenv("TAP_SECRET_KEY", "")
    BASE_URL    = os.getenv("BASE_URL", "http://localhost:8080")

    if req.gateway == "moyasar" and MOYASAR_KEY:
        import urllib.request, base64
        payload = {
            "amount":      int(req.amount * 100),  # Moyasar uses halalas
            "currency":    req.currency,
            "description": f"مُرمِم — {req.plan}",
            "callback_url": f"{BASE_URL}/payment/callback",
            "metadata":    {"email": req.email, "plan": req.plan},
            "source":      {"type": "creditcard"},
        }
        auth = base64.b64encode(f"{MOYASAR_KEY}:".encode()).decode()
        r = urllib.request.Request(
            "https://api.moyasar.com/v1/invoices",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Basic {auth}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(r, timeout=15) as res:
                data = json.loads(res.read())
                return {"redirect_url": data.get("url", "")}
        except Exception as e:
            log.error(f"Moyasar error: {e}")
            return {"error": str(e)}

    elif req.gateway == "tap" and TAP_KEY:
        import urllib.request
        payload = {
            "amount":   req.amount,
            "currency": req.currency,
            "customer": {"email": req.email, "first_name": req.name.split()[0],
                         "last_name": " ".join(req.name.split()[1:]) or ""},
            "source":   {"id": "src_all"},
            "redirect": {"url": f"{BASE_URL}/payment/callback"},
            "reference": {"transaction": f"zakira_{req.plan}"},
            "description": f"مُرمِم — {req.plan}",
        }
        r = urllib.request.Request(
            "https://api.tap.company/v2/charges",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {TAP_KEY}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(r, timeout=15) as res:
                data = json.loads(res.read())
                redirect = data.get("transaction", {}).get("url", "")
                return {"redirect_url": redirect}
        except Exception as e:
            log.error(f"Tap error: {e}")
            return {"error": str(e)}

    # Demo mode (no keys configured)
    log.info(f"Demo payment: {req.plan} via {req.gateway} for {req.email}")
    return {
        "demo": True,
        "message": f"Demo mode — configure MOYASAR_SECRET_KEY or TAP_SECRET_KEY",
        "plan": req.plan, "amount": req.amount, "email": req.email,
    }

@app.get("/payment/callback")
def payment_callback(tap_id: str = None, id: str = None, status: str = None):
    """Payment callback from Moyasar / Tap"""
    return {"status": status or "received", "id": tap_id or id}
