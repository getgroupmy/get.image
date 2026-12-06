"""Single-process GET.IMAGE MVP. Native macOS MFLUX inference."""
import io
import hashlib
import logging
import json
import os
import secrets
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(os.environ.get("GET_IMAGE_DATA", str(Path.home() / ".get-image"))).expanduser().resolve()
MAX_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000
PRESETS = {
    "professional_portrait": "Create a natural professional profile portrait of the same person, centered head and shoulders, neutral expression, plain white background, even studio lighting, neat dark clothing. Retain recognizable facial features, skin tone, hair and beard. This is an AI profile portrait, not an official identity document.",
    "white_background": "Replace the background with plain white. Preserve the subject, face, clothing and composition as closely as possible.",
}
STOP = threading.Event()
KEYS = {}

@contextmanager
def db():
    conn = sqlite3.connect(ROOT / "jobs.sqlite", timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()

def initialize():
    global KEYS
    config = json.loads(os.environ.get("GET_IMAGE_APP_KEYS", "{}"))
    if not isinstance(config, dict) or any(
        not isinstance(k, str) or not k or not isinstance(v, str) or len(v) < 32
        or v.startswith("REPLACE_") for k, v in config.items()
    ) or len(set(config.values())) != len(config):
        raise RuntimeError("Configure distinct random app keys (32+ characters).")
    KEYS = config
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    ROOT.chmod(0o700)
    with db() as c:
        c.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, owner TEXT NOT NULL, preset TEXT NOT NULL, prompt TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL)")
        c.execute("CREATE TABLE IF NOT EXISTS clients (name TEXT PRIMARY KEY, key_hash TEXT NOT NULL UNIQUE, enabled INTEGER NOT NULL DEFAULT 1)")
        c.execute("CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY, at REAL NOT NULL, action TEXT NOT NULL, subject TEXT NOT NULL)")
        c.execute("UPDATE jobs SET status='failed', prompt='' WHERE status='running'")
    # Reclaim orphaned uploads from interrupted jobs.
    with db() as c:
        failed = c.execute("SELECT id FROM jobs WHERE status='failed'").fetchall()
    for row in failed:
        shutil.rmtree(path_for(row["id"]), ignore_errors=True)

def owner(authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else ""
    for name, key in KEYS.items():
        if secrets.compare_digest(token.encode(), key.encode()):
            return name
    if token:
        digest = hashlib.sha256(token.encode()).hexdigest()
        with db() as c:
            client = c.execute("SELECT name FROM clients WHERE key_hash=? AND enabled=1", (digest,)).fetchone()
        if client:
            return client["name"]
    raise HTTPException(401, "Invalid application credentials")

def path_for(job_id):
    return ROOT / job_id

def claim():
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
        if row:
            c.execute("UPDATE jobs SET status='running' WHERE id=?", (row["id"],))
        return row

def run_job(row):
    directory = path_for(row["id"])
    editing = row["preset"] != "generate"
    exe = "mflux-generate-flux2-edit" if editing else "mflux-generate-flux2"
    cmd = [exe, "--model", "flux2-klein-4b", "--quantize", "4", "--steps", "4",
           "--seed", str(secrets.randbelow(2**31)), "--prompt=" + row["prompt"],
           "--width", "768", "--height", "992" if row["preset"] == "professional_portrait" else "768",
           "--low-ram", "--no-exif", "--output", str(directory / "raw.png")]
    if editing:
        cmd.extend(["--image-paths", str(directory / "input.png")])
    subprocess.run(cmd, cwd=directory, check=True, timeout=900,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with Image.open(directory / "raw.png") as im:
        out = im.convert("RGB")
        if row["preset"] == "professional_portrait":
            out = ImageOps.fit(out, (700, 900), method=Image.Resampling.LANCZOS)
        out.save(directory / "output.png", format="PNG")
    # Discard the raw model output and original upload after processing.
    (directory / "raw.png").unlink(missing_ok=True)
    (directory / "input.png").unlink(missing_ok=True)

def expire():
    cutoff = time.time() - int(os.environ.get("GET_IMAGE_RETENTION_HOURS", "24")) * 3600
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        rows = c.execute("SELECT id FROM jobs WHERE status IN ('succeeded','failed') AND created<?", (cutoff,)).fetchall()
        c.executemany("DELETE FROM jobs WHERE id=?", [(r["id"],) for r in rows])
    for row in rows:
        shutil.rmtree(path_for(row["id"]), ignore_errors=True)

def worker():
    while not STOP.is_set():
        try:
            expire()
            row = claim()
        except Exception:
            logging.exception("Queue unavailable")
            STOP.wait(5)
            continue
        if not row:
            STOP.wait(1)
            continue
        status = "succeeded"
        try:
            run_job(row)
        except Exception:
            status = "failed"
            shutil.rmtree(path_for(row["id"]), ignore_errors=True)
        with db() as c:
            c.execute("UPDATE jobs SET status=?, prompt='' WHERE id=?", (status, row["id"]))

@asynccontextmanager
async def lifespan(app):
    initialize()
    STOP.clear()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    yield
    STOP.set()
    thread.join(timeout=2)

app = FastAPI(title="GET.IMAGE", version="0.1.0", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok", "model_cli_available": bool(shutil.which("mflux-generate-flux2-edit")), "model": "flux2-klein-4b"}

def get_owned(job_id, application):
    with db() as c:
        row = c.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, application)).fetchone()
    if not row:
        raise HTTPException(404, "Job not found")
    return row

def public_job(row):
    job_id = row["id"]
    return {"id": job_id, "preset": row["preset"], "status": row["status"],
            "ai_generated": True, "official_id_eligible": False,
            "result": f"/v1/jobs/{job_id}/image" if row["status"] == "succeeded" else None}

@app.post("/v1/jobs", status_code=202)
def submit(preset: str = Form("custom_edit"), prompt: str = Form(""),
           image: UploadFile | None = File(None), application: str = Depends(owner)):
    if preset not in (*PRESETS, "custom_edit", "generate"):
        raise HTTPException(400, "Unknown preset")
    if len(prompt) > 1500:
        raise HTTPException(400, "Prompt too long")
    if preset in PRESETS:
        prompt = PRESETS[preset]
    elif not prompt.strip():
        raise HTTPException(400, "Prompt required")
    if (preset == "generate") != (image is None):
        raise HTTPException(400, "An input image is required only for editing")
    job_id = uuid.uuid4().hex
    directory = path_for(job_id)
    directory.mkdir(mode=0o700)
    try:
        if image is not None:
            raw = image.file.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise HTTPException(413, "Image exceeds 10 MB")
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    if im.format not in {"JPEG", "PNG", "WEBP"} or getattr(im, "n_frames", 1) != 1:
                        raise ValueError("Unsupported image")
                    if im.width * im.height > Image.MAX_IMAGE_PIXELS:
                        raise ValueError("Image too large")
                    clean = ImageOps.exif_transpose(im).convert("RGB")
                    clean.thumbnail((1536, 1536))
                    clean.save(directory / "input.png", format="PNG")
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
                raise HTTPException(400, "Invalid or unsupported image")
        with db() as c:
            c.execute("BEGIN IMMEDIATE")
            count = c.execute("SELECT COUNT(*) FROM jobs WHERE owner=? AND status IN ('queued','running')", (application,)).fetchone()[0]
            if count >= 10:
                raise HTTPException(429, "Application queue full")
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?)", (job_id, application, preset, prompt, "queued", time.time()))
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    finally:
        if image is not None:
            image.file.close()
    return {"id": job_id, "status": "queued", "ai_generated": True, "official_id_eligible": False}

@app.get("/v1/jobs/{job_id}")
def status(job_id: str, application: str = Depends(owner)):
    return public_job(get_owned(job_id, application))

@app.get("/v1/jobs/{job_id}/image")
def result(job_id: str, application: str = Depends(owner)):
    row = get_owned(job_id, application)
    if row["status"] != "succeeded":
        raise HTTPException(409, "Result not available")
    return FileResponse(path_for(row["id"]) / "output.png", media_type="image/png",
                        headers={"Cache-Control": "private, no-store", "X-AI-Generated": "true"})

@app.delete("/v1/jobs/{job_id}", status_code=204)
def delete(job_id: str, application: str = Depends(owner)):
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, application)).fetchone()
        if not row:
            raise HTTPException(404, "Job not found")
        if row["status"] == "running":
            raise HTTPException(409, "Job is running")
        c.execute("DELETE FROM jobs WHERE id=?", (job_id,))
    shutil.rmtree(path_for(job_id), ignore_errors=True)


from admin_console import install_admin
install_admin(app)
