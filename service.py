"""Single-process GET.IMAGE MVP. Native macOS MFLUX inference."""
import io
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
from types import SimpleNamespace

import hashlib
import hmac
import re

import jwt
from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

import system

ROOT = Path(os.environ.get("GET_IMAGE_DATA", str(Path.home() / ".get-image"))).expanduser().resolve()
MAX_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000
PRESETS = {
    # Name only what changes. Describing features to keep (for example "grey hairs") makes this model
    # exaggerate them, so the rest is left to "exactly as in the photo". Override with GET_IMAGE_PORTRAIT_PROMPT.
    "professional_portrait": os.environ.get("GET_IMAGE_PORTRAIT_PROMPT") or (
        "Make this a studio headshot of the same person: facing the camera straight on, eyes open and looking into "
        "the lens, neutral expression, plain white background, soft even front lighting, black collared shirt. "
        "Keep the face, hair and beard exactly as in the photo."),
    "white_background": "Replace the background with plain white. Preserve the subject, face, clothing and composition as closely as possible.",
}
# Model settings; change them in ~/.config/get-image/env on the Mac mini. 8-bit keeps more of the
# person's detail than 4-bit; the 4B model fits in memory either way on a 24 GB Mac mini.
QUANTIZE = os.environ.get("GET_IMAGE_QUANTIZE", "8")
STEPS = os.environ.get("GET_IMAGE_STEPS", "4")
PORTRAIT_SIZE = (896, 1152)  # 7:9, like a 35x45 mm photo
SQUARE_SIZE = (1024, 1024)
STOP = threading.Event()
KEYS = {}
MAX_ACTIVE_JOBS = 10
CURRENT = None  # the running model process, so shutdown can stop it
ACCESS = {}  # Cloudflare Access team domain and audience tag for the web page
CONSOLE_PREFIX = "console:"  # owner prefix for jobs started from the console's Try it tab
CONSOLE_HTML = Path(__file__).with_name("admin.html")
USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{2,59}")
SESSION_COOKIE = "getimage_session"
MIN_PASSWORD = 6  # short passwords are safe enough behind Cloudflare Access and the wrong-password lockout
FAILED_LOGINS = {}  # address -> times of recent wrong passwords

# Who may do what in the console, in the same shape as get.sms. Checks run on
# the server; the page only hides what a role cannot use.
PERMISSIONS = {
    "overview.view": "See the dashboard and API clients",
    "clients.manage": "Create and revoke API clients",
    "try.use": "Make images in Try it",
    "jobs.view": "See the status of jobs",
    "audit.view": "Check the audit trail",
    "users.manage": "Create console users and set their roles",
    "system.update": "Update get.image from the console",
}
ROLES = {
    "owner": {"perms": set(PERMISSIONS), "label": "Owner: everything, including console users and updates"},
    "admin": {"perms": set(PERMISSIONS) - {"users.manage", "system.update"},
              "label": "Admin: everything except console users and updates"},
    "operator": {"perms": {"overview.view", "try.use", "jobs.view"}, "label": "Operator: Try it and jobs; no API keys"},
    "auditor": {"perms": {"overview.view", "jobs.view", "audit.view"}, "label": "Auditor: read only"},
}
CLIENT_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{1,59}")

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
    if not isinstance(config, dict) or not config or any(
        not isinstance(k, str) or not k or not isinstance(v, str) or len(v) < 32
        or v.startswith("REPLACE_") for k, v in config.items()
    ) or len(set(config.values())) != len(config):
        raise RuntimeError("Configure distinct random app keys (32+ characters).")
    if any(name.startswith(CONSOLE_PREFIX) for name in config):
        raise RuntimeError(f"App names must not start with {CONSOLE_PREFIX!r}.")
    KEYS = config
    team = os.environ.get("GET_IMAGE_ACCESS_TEAM", "").strip().removeprefix("https://").rstrip("/")
    aud = os.environ.get("GET_IMAGE_ACCESS_AUD", "").strip()
    if bool(team) != bool(aud):
        raise RuntimeError("Set both GET_IMAGE_ACCESS_TEAM and GET_IMAGE_ACCESS_AUD, or neither.")
    ACCESS.clear()
    if team:
        ACCESS.update(team=team, aud=aud)
    setup_storage()
    try:
        system.note_startup()
    except Exception:  # noqa: BLE001 - the change log must never stop the service
        pass
    with db() as c:
        interrupted = [r["id"] for r in c.execute("SELECT id FROM jobs WHERE status='running'")]
        c.execute("UPDATE jobs SET status='failed', prompt='' WHERE status='running'")
        c.execute("UPDATE usage SET status='failed', finished=? WHERE status='running'", (time.time(),))
    # Jobs cut off by a crash or restart must not leave user uploads on disk.
    for job_id in interrupted:
        shutil.rmtree(path_for(job_id), ignore_errors=True)

def setup_storage():
    """Create the data folder and tables. Safe while the service runs (used by the add-user command)."""
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    ROOT.chmod(0o700)
    system.LOG_DIR = ROOT
    with db() as c:
        c.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, owner TEXT NOT NULL, preset TEXT NOT NULL, prompt TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL)")
        # API clients made in the console; only a hash of each key is kept.
        c.execute("CREATE TABLE IF NOT EXISTS clients (id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, key_hash TEXT NOT NULL UNIQUE, key_prefix TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL)")
        # One line per job, kept after the job and its image are deleted. No prompt or image.
        c.execute("CREATE TABLE IF NOT EXISTS usage (job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, preset TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, finished REAL)")
        c.execute("CREATE TABLE IF NOT EXISTS audit (at REAL NOT NULL, action TEXT NOT NULL, target TEXT, by TEXT, origin TEXT)")
        c.execute("CREATE TABLE IF NOT EXISTS admin_users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, role TEXT NOT NULL, created REAL NOT NULL, last_login REAL)")
    key_file = ROOT / "session.key"
    if not key_file.exists():
        fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(secrets.token_bytes(32))

def key_hash(key):
    return hashlib.sha256(key.encode()).hexdigest()

def owner(authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else ""
    for name, key in KEYS.items():
        if secrets.compare_digest(token.encode(), key.encode()):
            return name
    if token:
        with db() as c:
            row = c.execute("SELECT name FROM clients WHERE key_hash=? AND active=1", (key_hash(token),)).fetchone()
        if row:
            return row["name"]
    raise HTTPException(401, "Invalid application credentials")

_JWKS = {}

def access_jwks(team):
    """Signing keys Cloudflare Access uses for this team, cached and refreshed hourly."""
    if team not in _JWKS:
        _JWKS[team] = jwt.PyJWKClient(f"https://{team}/cdn-cgi/access/certs", lifespan=3600)
    return _JWKS[team]

def access_gate(cf_access_jwt_assertion: str = Header(default="")):
    """When Cloudflare Access is configured, check its login token on every console request.

    This is checked here as well as at Cloudflare, so the console stays closed even if a
    request reaches the service without passing Access. The console's own sign-in follows.
    """
    if not ACCESS:
        return None
    try:
        key = access_jwks(ACCESS["team"]).get_signing_key_from_jwt(cf_access_jwt_assertion).key
        claims = jwt.decode(cf_access_jwt_assertion, key, algorithms=["RS256"], audience=ACCESS["aud"],
                            issuer=f"https://{ACCESS['team']}", options={"require": ["exp", "aud", "iss"]})
    except jwt.PyJWTError:
        raise HTTPException(403, "Sign in through Cloudflare Access")
    return claims.get("email")

def hash_password(password):
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"

def check_password(password, stored):
    try:
        _, salt, want = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1, dklen=32)
    except ValueError:
        return False
    return hmac.compare_digest(got.hex(), want)

def session_key():
    return (ROOT / "session.key").read_bytes()

def make_session(username, remember):
    exp = int(time.time()) + (30 * 86400 if remember else 12 * 3600)
    body = f"{username}|{exp}"
    sig = hmac.new(session_key(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}|{sig}", (30 * 86400 if remember else None)

def read_session(value):
    try:
        username, exp, sig = (value or "").split("|")
        good = hmac.new(session_key(), f"{username}|{exp}".encode(), hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, good) and int(exp) > time.time():
            return username
    except (ValueError, OSError):
        pass
    return None

def signed_in(request: Request):
    """The console user from the session cookie. Deleting a user or changing a role applies at once."""
    username = read_session(request.cookies.get(SESSION_COOKIE))
    if username:
        with db() as c:
            row = c.execute("SELECT username, role FROM admin_users WHERE username=?", (username,)).fetchone()
        if row and row["role"] in ROLES:
            return {"username": row["username"], "role": row["role"]}
    raise HTTPException(401, "Signed out")

def need(perm):
    def check(user: dict = Depends(signed_in)):
        if perm not in ROLES[user["role"]]["perms"]:
            raise HTTPException(403, "Your role cannot do this: " + PERMISSIONS[perm].lower())
        return user
    return check

def same_origin(x_requested_with: str = Header(default="")):
    """Changes from the console must carry a header other sites cannot send without CORS."""
    if x_requested_with != "get-image":
        raise HTTPException(403, "Missing request header")

def path_for(job_id):
    return ROOT / job_id

def claim():
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
        if row:
            c.execute("UPDATE jobs SET status='running' WHERE id=?", (row["id"],))
            c.execute("UPDATE usage SET status='running' WHERE job_id=?", (row["id"],))
        return row

def run_model(cmd, cwd):
    """Run the model CLI, stopping it if the service shuts down."""
    global CURRENT
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    CURRENT = proc
    try:
        deadline = time.monotonic() + 900
        while proc.poll() is None:
            if STOP.is_set() or time.monotonic() > deadline:
                proc.kill()
                proc.wait()
                raise RuntimeError("Model run interrupted")
            STOP.wait(0.5)
    finally:
        CURRENT = None
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)

def run_job(row):
    directory = path_for(row["id"])
    editing = row["preset"] != "generate"
    exe = "mflux-generate-flux2-edit" if editing else "mflux-generate-flux2"
    width, height = PORTRAIT_SIZE if row["preset"] == "professional_portrait" else SQUARE_SIZE
    cmd = [exe, "--model", "flux2-klein-4b", "--quantize", QUANTIZE, "--steps", STEPS,
           "--seed", str(secrets.randbelow(2**31)), "--prompt=" + row["prompt"],
           "--width", str(width), "--height", str(height),
           "--low-ram", "--no-exif", "--output", str(directory / "raw.png")]
    if editing:
        cmd.extend(["--image-paths", str(directory / "input.png")])
        if (directory / "ref.png").exists():
            cmd.append(str(directory / "ref.png"))
    run_model(cmd, directory)
    with Image.open(directory / "raw.png") as im:
        out = im.convert("RGB")
        if row["preset"] == "professional_portrait":
            out = ImageOps.fit(out, PORTRAIT_SIZE, method=Image.Resampling.LANCZOS)
        out.save(directory / "output.png", format="PNG")
    # Discard the raw model output and original upload after processing.
    (directory / "raw.png").unlink(missing_ok=True)
    (directory / "input.png").unlink(missing_ok=True)
    (directory / "ref.png").unlink(missing_ok=True)

def worker():
    while not STOP.is_set():
        row = claim()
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
            c.execute("UPDATE usage SET status=?, finished=? WHERE job_id=?", (status, time.time(), row["id"]))

@asynccontextmanager
async def lifespan(app):
    initialize()
    STOP.clear()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    yield
    STOP.set()
    proc = CURRENT
    if proc is not None and proc.poll() is None:
        proc.kill()
    thread.join(timeout=10)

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

def active_jobs(application, conn=None):
    query = "SELECT COUNT(*) FROM jobs WHERE owner=? AND status IN ('queued','running')"
    if conn is not None:
        return conn.execute(query, (application,)).fetchone()[0]
    with db() as c:
        return c.execute(query, (application,)).fetchone()[0]

def flatten(im):
    """Convert to RGB, putting transparent areas on white rather than black."""
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return im.convert("RGB")

def save_upload(upload, target):
    raw = upload.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in {"JPEG", "PNG", "WEBP"} or getattr(im, "n_frames", 1) != 1:
                raise ValueError("Unsupported image")
            if im.width * im.height > Image.MAX_IMAGE_PIXELS:
                raise ValueError("Image too large")
            clean = flatten(ImageOps.exif_transpose(im))
            clean.thumbnail((1536, 1536))
            clean.save(target, format="PNG")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(400, "Invalid or unsupported image")

def create_job(application, preset, prompt, image, reference=None):
    """reference: an optional second image the instructions can refer to (custom edits only)."""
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
    if reference is not None and preset != "custom_edit":
        raise HTTPException(400, "A reference image works only with your own instructions")
    # Cheap early check so a full queue does not cost decoding work; the
    # authoritative check is repeated in the insert transaction below.
    if active_jobs(application) >= MAX_ACTIVE_JOBS:
        raise HTTPException(429, "Application queue full")
    job_id = uuid.uuid4().hex
    directory = path_for(job_id)
    directory.mkdir(mode=0o700)
    try:
        if image is not None:
            save_upload(image, directory / "input.png")
        if reference is not None:
            save_upload(reference, directory / "ref.png")
        with db() as c:
            c.execute("BEGIN IMMEDIATE")
            if active_jobs(application, c) >= MAX_ACTIVE_JOBS:
                raise HTTPException(429, "Application queue full")
            now = time.time()
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?)", (job_id, application, preset, prompt, "queued", now))
            c.execute("INSERT INTO usage (job_id, owner, preset, status, created) VALUES (?,?,?,?,?)",
                      (job_id, application, preset, "queued", now))
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    finally:
        for upload in (image, reference):
            if upload is not None:
                upload.file.close()
    return {"id": job_id, "status": "queued", "ai_generated": True, "official_id_eligible": False}

def result_file(job_id, application):
    row = get_owned(job_id, application)
    if row["status"] != "succeeded":
        raise HTTPException(409, "Result not available")
    return FileResponse(path_for(row["id"]) / "output.png", media_type="image/png",
                        headers={"Cache-Control": "private, no-store", "X-AI-Generated": "true"})

def delete_job(job_id, application):
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, application)).fetchone()
        if not row:
            raise HTTPException(404, "Job not found")
        if row["status"] == "running":
            raise HTTPException(409, "Job is running")
        c.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        c.execute("UPDATE usage SET status='cancelled', finished=? WHERE job_id=? AND status='queued'",
                  (time.time(), job_id))
    shutil.rmtree(path_for(job_id), ignore_errors=True)

# Backend API: trusted application servers holding an app key.

@app.post("/v1/jobs", status_code=202)
def submit(preset: str = Form("custom_edit"), prompt: str = Form(""),
           image: UploadFile | None = File(None), application: str = Depends(owner)):
    return create_job(application, preset, prompt, image)

@app.get("/v1/jobs/{job_id}")
def status(job_id: str, application: str = Depends(owner)):
    return public_job(get_owned(job_id, application))

@app.get("/v1/jobs/{job_id}/image")
def result(job_id: str, application: str = Depends(owner)):
    return result_file(job_id, application)

@app.delete("/v1/jobs/{job_id}", status_code=204)
def delete(job_id: str, application: str = Depends(owner)):
    delete_job(job_id, application)


# Console at /admin, laid out like the get.sms and get.ocr consoles. Cloudflare Access (when
# configured) guards the path; console users then sign in with a username and password.

CONSOLE_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                               "img-src 'self' blob:; connect-src 'self'; form-action 'none'; "
                               "frame-ancestors 'none'; base-uri 'none'",
    "X-Frame-Options": "DENY",
    "Cache-Control": "private, no-store",
    "Referrer-Policy": "no-referrer",
}
admin = APIRouter(prefix="/admin", include_in_schema=False, dependencies=[Depends(access_gate)])
changes = [Depends(same_origin)]

def audit(action, target, who, request):
    origin = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "")
    with db() as c:
        c.execute("INSERT INTO audit VALUES (?,?,?,?,?)", (time.time(), action, target[:160], who, origin[:60]))

def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)) if t else None

def caller(request):
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")

def try_owner(user):
    return CONSOLE_PREFIX + user["username"]

@admin.get("", response_class=HTMLResponse)
def console_page():
    return HTMLResponse(CONSOLE_HTML.read_text(), headers=CONSOLE_HEADERS)

# --- sign-in ---

@admin.post("/session/login", dependencies=changes)
def console_login(request: Request, username: str = Form(...), password: str = Form(...), remember: bool = Form(False)):
    address, now = caller(request), time.time()
    recent = [t for t in FAILED_LOGINS.get(address, []) if now - t < 300]
    FAILED_LOGINS[address] = recent
    if len(recent) >= 10:
        raise HTTPException(429, "Too many wrong passwords from this address; wait five minutes")
    username = username.strip().lower()
    with db() as c:
        row = c.execute("SELECT * FROM admin_users WHERE username=?", (username,)).fetchone()
    if not row or not check_password(password, row["password_hash"]):
        recent.append(now)
        raise HTTPException(401, "Wrong username or password")
    with db() as c:
        c.execute("UPDATE admin_users SET last_login=? WHERE username=?", (now, username))
    audit("user.signed_in", username, username, request)
    value, max_age = make_session(username, remember)
    resp = JSONResponse({"username": username, "role": row["role"]})
    resp.set_cookie(SESSION_COOKIE, value, max_age=max_age, path="/admin", httponly=True, secure=True, samesite="strict")
    return resp

@admin.post("/session/logout", dependencies=changes)
def console_logout():
    resp = JSONResponse({"signed_out": True})
    resp.delete_cookie(SESSION_COOKIE, path="/admin")
    return resp

@admin.get("/session/me")
def console_me(user: dict = Depends(signed_in)):
    return {**user, "perms": sorted(ROLES[user["role"]]["perms"])}

@admin.post("/api/account/password", dependencies=changes)
def console_change_password(request: Request, current: str = Form(...), new: str = Form(...),
                            user: dict = Depends(signed_in)):
    if not MIN_PASSWORD <= len(new) <= 200:
        raise HTTPException(400, "The new password needs 6 to 200 characters")
    with db() as c:
        row = c.execute("SELECT password_hash FROM admin_users WHERE username=?", (user["username"],)).fetchone()
        if not check_password(current, row["password_hash"]):
            raise HTTPException(400, "The current password is wrong")
        c.execute("UPDATE admin_users SET password_hash=? WHERE username=?", (hash_password(new), user["username"]))
    audit("user.password_changed", user["username"], user["username"], request)
    return {"changed": True}

# --- dashboard, API clients and jobs ---

@admin.get("/api/overview")
def console_overview(user: dict = Depends(need("overview.view"))):
    day_ago = time.time() - 86400
    with db() as c:
        totals = c.execute("""SELECT COUNT(*) total, SUM(created>=?) today, SUM(status='succeeded') ok,
                              SUM(status='failed') failed, SUM(status IN ('queued','running')) active,
                              AVG(CASE WHEN status='succeeded' THEN finished-created END) avg_s
                              FROM usage WHERE owner NOT LIKE 'console:%'""", (day_ago,)).fetchone()
        per = {r["owner"]: r for r in c.execute(
            "SELECT owner, COUNT(*) n, SUM(status='failed') failed, MAX(created) last FROM usage GROUP BY owner")}
        rows = c.execute("SELECT * FROM clients ORDER BY created DESC").fetchall()

    def usage_of(name):
        u = per.get(name)
        return {"jobs": u["n"] if u else 0, "failed": (u["failed"] or 0) if u else 0, "last_used_at": iso(u["last"]) if u else None}

    clients = [{"id": None, "name": n, "key_prefix": None, "active": True, "created_at": None, "from_config": True,
                **usage_of(n)} for n in KEYS]
    clients += [{"id": r["id"], "name": r["name"], "key_prefix": r["key_prefix"], "active": bool(r["active"]),
                 "created_at": iso(r["created"]), "from_config": False, **usage_of(r["name"])} for r in rows]
    return {"model_cli_available": bool(shutil.which("mflux-generate-flux2-edit")),
            "stats": {"jobs": totals["total"], "today": totals["today"] or 0, "succeeded": totals["ok"] or 0,
                      "failed": totals["failed"] or 0, "active": totals["active"] or 0,
                      "avg_seconds": round(totals["avg_s"]) if totals["avg_s"] else None},
            "clients": clients}

@admin.post("/api/clients", status_code=201, dependencies=changes)
def console_create_client(request: Request, name: str = Form(...), user: dict = Depends(need("clients.manage"))):
    name = name.strip().lower()
    if not CLIENT_NAME.fullmatch(name) or name.startswith(CONSOLE_PREFIX) or name in KEYS:
        raise HTTPException(400, "Use 2-60 lowercase letters, digits, dots, dashes or underscores, not already in use")
    key = "gi_" + secrets.token_urlsafe(32)
    cid = "cli_" + secrets.token_hex(6)
    try:
        with db() as c:
            c.execute("INSERT INTO clients VALUES (?,?,?,?,1,?)", (cid, name, key_hash(key), key[:9], time.time()))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "A client with that name already exists")
    audit("client.created", f"{cid} {name}", user["username"], request)
    # The key is shown this once; only its hash is kept.
    return {"id": cid, "name": name, "api_key": key}

@admin.delete("/api/clients/{cid}", status_code=204, dependencies=changes)
def console_revoke_client(cid: str, request: Request, user: dict = Depends(need("clients.manage"))):
    with db() as c:
        row = c.execute("SELECT name FROM clients WHERE id=? AND active=1", (cid,)).fetchone()
        if not row:
            raise HTTPException(404, "Client not found")
        c.execute("UPDATE clients SET active=0 WHERE id=?", (cid,))
    audit("client.revoked", f"{cid} {row['name']}", user["username"], request)

@admin.get("/api/jobs")
def console_jobs(user: dict = Depends(need("jobs.view"))):
    """Status only. Prompts and images stay readable only with the client's key."""
    with db() as c:
        rows = c.execute("SELECT * FROM usage ORDER BY created DESC LIMIT 100").fetchall()
    return {"jobs": [{"id": r["job_id"], "client": "console" if r["owner"].startswith(CONSOLE_PREFIX) else r["owner"],
                      "preset": r["preset"], "status": r["status"], "created_at": iso(r["created"]),
                      "seconds": round(r["finished"] - r["created"]) if r["finished"] else None} for r in rows]}

@admin.get("/api/audit")
def console_audit(user: dict = Depends(need("audit.view"))):
    with db() as c:
        rows = c.execute("SELECT * FROM audit ORDER BY at DESC LIMIT 200").fetchall()
    return {"events": [{"at": iso(r["at"]), "action": r["action"], "target": r["target"], "by": r["by"],
                        "origin": r["origin"]} for r in rows]}

# --- Try it: each console user's own images ---

@admin.get("/api/try")
def console_try_list(user: dict = Depends(need("try.use"))):
    with db() as c:
        rows = c.execute("SELECT * FROM jobs WHERE owner=? ORDER BY created DESC LIMIT 30", (try_owner(user),)).fetchall()
    return {"jobs": [{**public_job(r), "created_at": iso(r["created"]),
                      "result": f"/admin/api/try/{r['id']}/image" if r["status"] == "succeeded" else None}
                     for r in rows]}

@admin.post("/api/try", status_code=202, dependencies=changes)
def console_try(preset: str = Form("custom_edit"), prompt: str = Form(""), versions: int = Form(1),
                image: UploadFile | None = File(None), reference: UploadFile | None = File(None),
                user: dict = Depends(need("try.use"))):
    """Start 1-4 versions of the same request. Each gets its own random seed, so they differ.
    reference is an optional second image, e.g. "use the beard from image 2"."""
    if not 1 <= versions <= 4:
        raise HTTPException(400, "Make 1 to 4 versions")
    def read(upload):
        if upload is None:
            return None
        try:
            return upload.file.read(MAX_BYTES + 1)
        finally:
            upload.file.close()
    raw, ref = read(image), read(reference)
    copy = lambda data: SimpleNamespace(file=io.BytesIO(data)) if data is not None else None
    started = []
    for _ in range(versions):
        try:
            started.append(create_job(try_owner(user), preset, prompt, copy(raw), copy(ref)))
        except HTTPException:
            if not started:
                raise
            break  # the queue filled up part-way: keep the versions already started
    return {"jobs": started}

@admin.get("/api/try/{job_id}/image")
def console_try_image(job_id: str, user: dict = Depends(need("try.use"))):
    return result_file(job_id, try_owner(user))

@admin.delete("/api/try/{job_id}", status_code=204, dependencies=changes)
def console_try_delete(job_id: str, user: dict = Depends(need("try.use"))):
    delete_job(job_id, try_owner(user))

# --- console users ---

@admin.get("/api/users")
def console_users(user: dict = Depends(need("users.manage"))):
    with db() as c:
        rows = c.execute("SELECT username, role, created, last_login FROM admin_users ORDER BY created").fetchall()
    return {"users": [{"username": r["username"], "role": r["role"], "created_at": iso(r["created"]),
                       "last_login_at": iso(r["last_login"])} for r in rows],
            "roles": {k: v["label"] for k, v in ROLES.items()}, "permissions": PERMISSIONS}

def owners_left(c, without):
    return c.execute("SELECT COUNT(*) FROM admin_users WHERE role='owner' AND username<>?", (without,)).fetchone()[0]

@admin.post("/api/users", status_code=201, dependencies=changes)
def console_create_user(request: Request, username: str = Form(...), password: str = Form(...),
                        role: str = Form("operator"), user: dict = Depends(need("users.manage"))):
    username = username.strip().lower()
    if not USERNAME.fullmatch(username):
        raise HTTPException(400, "Username: 3-60 lowercase letters, digits, dots, dashes or underscores")
    if not MIN_PASSWORD <= len(password) <= 200:
        raise HTTPException(400, "The password needs 6 to 200 characters")
    if role not in ROLES:
        raise HTTPException(400, "Role must be one of " + ", ".join(ROLES))
    try:
        with db() as c:
            c.execute("INSERT INTO admin_users VALUES (?,?,?,?,NULL)", (username, hash_password(password), role, time.time()))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "That username is taken")
    audit("user.created", f"{username} as {role}", user["username"], request)
    return {"username": username, "role": role}

@admin.patch("/api/users/{username}", dependencies=changes)
def console_change_user(username: str, request: Request, role: str | None = Form(None), password: str | None = Form(None),
                        user: dict = Depends(need("users.manage"))):
    with db() as c:
        row = c.execute("SELECT role FROM admin_users WHERE username=?", (username,)).fetchone()
        if not row:
            raise HTTPException(404, "No such user")
        if role is not None:
            if role not in ROLES:
                raise HTTPException(400, "Role must be one of " + ", ".join(ROLES))
            if row["role"] == "owner" and role != "owner" and not owners_left(c, username):
                raise HTTPException(400, "Keep at least one owner")
            c.execute("UPDATE admin_users SET role=? WHERE username=?", (role, username))
        if password is not None:
            if not MIN_PASSWORD <= len(password) <= 200:
                raise HTTPException(400, "The password needs 6 to 200 characters")
            c.execute("UPDATE admin_users SET password_hash=? WHERE username=?", (hash_password(password), username))
    what = ", ".join(x for x in (f"role {role}" if role else "", "password reset" if password else "") if x)
    audit("user.changed", f"{username}: {what or 'nothing'}", user["username"], request)
    return {"username": username, "role": role or row["role"]}

@admin.delete("/api/users/{username}", status_code=204, dependencies=changes)
def console_delete_user(username: str, request: Request, user: dict = Depends(need("users.manage"))):
    if username == user["username"]:
        raise HTTPException(400, "You cannot delete yourself")
    with db() as c:
        row = c.execute("SELECT role FROM admin_users WHERE username=?", (username,)).fetchone()
        if not row:
            raise HTTPException(404, "No such user")
        if row["role"] == "owner" and not owners_left(c, username):
            raise HTTPException(400, "Keep at least one owner")
        c.execute("DELETE FROM admin_users WHERE username=?", (username,))
    audit("user.deleted", username, user["username"], request)

# --- changelog and update ---

@admin.get("/api/changelog")
def console_changelog(user: dict = Depends(signed_in)):
    return {"current": system.version(), "entries": system.changelog()}

@admin.get("/api/system")
def console_system(user: dict = Depends(need("system.update"))):
    try:
        return system.check()
    except system.UpdateError as exc:
        raise HTTPException(502, str(exc))

@admin.post("/api/system/update", dependencies=changes)
def console_update(request: Request, user: dict = Depends(need("system.update"))):
    with db() as c:
        if c.execute("SELECT COUNT(*) FROM jobs WHERE status='running'").fetchone()[0]:
            raise HTTPException(409, "An image is being made right now; try again when it has finished")
    try:
        result = system.update()
    except system.UpdateError as exc:
        system.record({"status": "failed", "how": "console", "by": user["username"], "error": str(exc)[:800]})
        audit("system.update_failed", str(exc)[:150], user["username"], request)
        raise HTTPException(409, str(exc))
    system.record({"status": "updated", "how": "console", "by": user["username"], "from": result["from"],
                   "to": result["to"], "changes": result["applied"]})
    audit("system.updated", f"{result['from']} -> {result['to']}", user["username"], request)
    system.restart_soon()
    return result

app.include_router(admin)


def add_user_command(argv):
    """python service.py add-user NAME [ROLE]: create or reset a console user from the Mac's terminal."""
    import getpass
    if len(argv) not in (1, 2):
        raise SystemExit("usage: python service.py add-user USERNAME [owner|admin|operator|auditor]")
    username, role = argv[0].strip().lower(), (argv[1] if len(argv) == 2 else "owner")
    if not USERNAME.fullmatch(username) or role not in ROLES:
        raise SystemExit("Username: 3-60 lowercase letters, digits, dots, dashes or underscores; role: " + ", ".join(ROLES))
    password = getpass.getpass("Password (6+ characters): ")
    if not MIN_PASSWORD <= len(password) <= 200 or password != getpass.getpass("Again: "):
        raise SystemExit("Passwords differ or are not 6 to 200 characters; nothing changed.")
    setup_storage()
    with db() as c:
        existed = c.execute("SELECT 1 FROM admin_users WHERE username=?", (username,)).fetchone()
        c.execute("INSERT INTO admin_users VALUES (?,?,?,?,NULL) ON CONFLICT(username) DO UPDATE SET "
                  "password_hash=excluded.password_hash, role=excluded.role", (username, hash_password(password), role, time.time()))
        c.execute("INSERT INTO audit VALUES (?,?,?,?,?)", (time.time(), "user.reset" if existed else "user.created",
                                                         f"{username} as {role}", "terminal", "Mac mini"))
    print(("Updated " if existed else "Created ") + f"{username} ({role}). Sign in at /admin.")


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["add-user"]:
        add_user_command(sys.argv[2:])
    else:
        raise SystemExit("usage: python service.py add-user USERNAME [ROLE]")
