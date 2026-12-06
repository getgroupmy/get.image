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

import hashlib
import html
import re

import jwt
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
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
MAX_ACTIVE_JOBS = 10
CURRENT = None  # the running model process, so shutdown can stop it
ACCESS = {}  # Cloudflare Access team domain and audience tag for the web page
CONSOLE_PREFIX = "console:"  # owner prefix for jobs started from the console's Try it tab
CONSOLE_HTML = Path(__file__).with_name("admin.html")
OWNERS = set()  # console owners, from GET_IMAGE_CONSOLE_OWNERS; they manage who else can sign in
ROLES = ("admin", "viewer")
EMAIL = re.compile(r"[^@\s]{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,24}")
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
    OWNERS.clear()
    OWNERS.update(e.strip().lower() for e in os.environ.get("GET_IMAGE_CONSOLE_OWNERS", "").split(",") if e.strip())
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    ROOT.chmod(0o700)
    with db() as c:
        c.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, owner TEXT NOT NULL, preset TEXT NOT NULL, prompt TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL)")
        # API clients made in the console; only a hash of each key is kept.
        c.execute("CREATE TABLE IF NOT EXISTS clients (id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, key_hash TEXT NOT NULL UNIQUE, key_prefix TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL)")
        # One line per job, kept after the job and its image are deleted. No prompt or image.
        c.execute("CREATE TABLE IF NOT EXISTS usage (job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, preset TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, finished REAL)")
        c.execute("CREATE TABLE IF NOT EXISTS audit (at REAL NOT NULL, action TEXT NOT NULL, target TEXT, by TEXT, origin TEXT)")
        # People allowed into the console besides the owners. Cloudflare Access only proves they own the email.
        c.execute("CREATE TABLE IF NOT EXISTS console_users (email TEXT PRIMARY KEY, role TEXT NOT NULL, added_by TEXT NOT NULL, created REAL NOT NULL, last_seen REAL)")
        interrupted = [r["id"] for r in c.execute("SELECT id FROM jobs WHERE status='running'")]
        c.execute("UPDATE jobs SET status='failed', prompt='' WHERE status='running'")
        c.execute("UPDATE usage SET status='failed', finished=? WHERE status='running'", (time.time(),))
    # Jobs cut off by a crash or restart must not leave user uploads on disk.
    for job_id in interrupted:
        shutil.rmtree(path_for(job_id), ignore_errors=True)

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

def access_email(cf_access_jwt_assertion: str = Header(default="")):
    """The signed-in person's email, from the login token Cloudflare Access adds.

    The token is verified here as well as at Cloudflare, so the console stays
    closed even if a request reaches the service without passing Access.
    """
    if not ACCESS:
        raise HTTPException(404, "Not Found")
    try:
        key = access_jwks(ACCESS["team"]).get_signing_key_from_jwt(cf_access_jwt_assertion).key
        claims = jwt.decode(cf_access_jwt_assertion, key, algorithms=["RS256"], audience=ACCESS["aud"],
                            issuer=f"https://{ACCESS['team']}", options={"require": ["exp", "aud", "iss"]})
    except jwt.PyJWTError:
        raise HTTPException(403, "Sign in through Cloudflare Access")
    email = claims.get("email")
    if not isinstance(email, str) or "@" not in email:
        raise HTTPException(403, "Sign in through Cloudflare Access")
    return email.lower()

def role_of(email):
    if email in OWNERS:
        return "owner"
    with db() as c:
        row = c.execute("SELECT role FROM console_users WHERE email=?", (email,)).fetchone()
        if row:
            c.execute("UPDATE console_users SET last_seen=? WHERE email=?", (time.time(), email))
    return row["role"] if row else None

def console_user(email: str = Depends(access_email)):
    """Only owners and people on the console's People list get in."""
    if not role_of(email):
        raise HTTPException(403, "This email is not on the console's list of people")
    return email

def console_admin(email: str = Depends(console_user)):
    if role_of(email) not in ("owner", "admin"):
        raise HTTPException(403, "Viewers may look and try images, not change settings")
    return email

def console_owner(email: str = Depends(console_user)):
    if role_of(email) != "owner":
        raise HTTPException(403, "Only an owner manages who can sign in")
    return email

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
    cmd = [exe, "--model", "flux2-klein-4b", "--quantize", "4", "--steps", "4",
           "--seed", str(secrets.randbelow(2**31)), "--prompt=" + row["prompt"],
           "--width", "768", "--height", "992" if row["preset"] == "professional_portrait" else "768",
           "--low-ram", "--no-exif", "--output", str(directory / "raw.png")]
    if editing:
        cmd.extend(["--image-paths", str(directory / "input.png")])
    run_model(cmd, directory)
    with Image.open(directory / "raw.png") as im:
        out = im.convert("RGB")
        if row["preset"] == "professional_portrait":
            out = ImageOps.fit(out, (700, 900), method=Image.Resampling.LANCZOS)
        out.save(directory / "output.png", format="PNG")
    # Discard the raw model output and original upload after processing.
    (directory / "raw.png").unlink(missing_ok=True)
    (directory / "input.png").unlink(missing_ok=True)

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

def create_job(application, preset, prompt, image):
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
    # Cheap early check so a full queue does not cost decoding work; the
    # authoritative check is repeated in the insert transaction below.
    if active_jobs(application) >= MAX_ACTIVE_JOBS:
        raise HTTPException(429, "Application queue full")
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
                    clean = flatten(ImageOps.exif_transpose(im))
                    clean.thumbnail((1536, 1536))
                    clean.save(directory / "input.png", format="PNG")
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
                raise HTTPException(400, "Invalid or unsupported image")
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
        if image is not None:
            image.file.close()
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


# Console at /admin: people signed in through Cloudflare Access (protected path image.getcdn.link/admin).

CONSOLE_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                               "img-src 'self' blob:; connect-src 'self'; form-action 'none'; "
                               "frame-ancestors 'none'; base-uri 'none'",
    "X-Frame-Options": "DENY",
    "Cache-Control": "private, no-store",
    "Referrer-Policy": "no-referrer",
}

def audit(action, target, who, request):
    origin = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "")
    with db() as c:
        c.execute("INSERT INTO audit VALUES (?,?,?,?,?)", (time.time(), action, target[:160], who, origin[:60]))

def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)) if t else None

NO_ACCESS_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>GET IMAGE console</title>
<style>:root{--bg:#f6f7f9;--card:#fff;--ink:#16202c;--muted:#5b6777;--line:#dfe3e9;--accent:#6d3fd1}
@media (prefers-color-scheme:dark){:root{--bg:#12161c;--card:#1a2029;--ink:#e8ecf1;--muted:#9aa6b5;--line:#2c3541;--accent:#b19cf7}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:520px;margin:12vh auto;padding:0 16px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px}
h1{font-size:17px;margin:0 0 10px}p{margin:0 0 10px;color:var(--muted)}a{color:var(--accent)}</style></head>
<body><main><div class="card"><h1>No access to GET IMAGE</h1>
<p>You are signed in as <b id="who"></b>, but this email is not on the console's list of people.</p>
<p>Ask an owner to add you on the People page, then reload this page.</p>
<p><a href="/cdn-cgi/access/logout">Sign out and use another email</a></p></div></main></body></html>"""

@app.get("/admin", response_class=HTMLResponse, include_in_schema=False)
def console_page(email: str = Depends(access_email)):
    if not role_of(email):
        page = NO_ACCESS_HTML.replace('<b id="who"></b>', "<b>" + html.escape(email) + "</b>")
        return HTMLResponse(page, status_code=403, headers=CONSOLE_HEADERS)
    return HTMLResponse(CONSOLE_HTML.read_text(), headers=CONSOLE_HEADERS)

@app.get("/admin/api/overview", include_in_schema=False)
def console_overview(user: str = Depends(console_user)):
    day_ago = time.time() - 86400
    with db() as c:
        totals = c.execute("""SELECT COUNT(*) total, SUM(created>=?) today, SUM(status='succeeded') ok,
                              SUM(status='failed') failed, SUM(status IN ('queued','running')) active,
                              AVG(CASE WHEN status='succeeded' THEN finished-created END) avg_s
                              FROM usage WHERE owner NOT LIKE 'console:%'""", (day_ago,)).fetchone()
        per = {r["owner"]: r for r in c.execute(
            "SELECT owner, COUNT(*) n, SUM(status='failed') failed, MAX(created) last FROM usage GROUP BY owner")}
        rows = c.execute("SELECT * FROM clients ORDER BY created DESC").fetchall()
        log = c.execute("SELECT * FROM audit ORDER BY at DESC LIMIT 30").fetchall()

    def usage_of(name):
        u = per.get(name)
        return {"jobs": u["n"] if u else 0, "failed": (u["failed"] or 0) if u else 0, "last_used_at": iso(u["last"]) if u else None}

    clients = [{"id": None, "name": n, "key_prefix": None, "active": True, "created_at": None, "from_config": True,
                **usage_of(n)} for n in KEYS]
    clients += [{"id": r["id"], "name": r["name"], "key_prefix": r["key_prefix"], "active": bool(r["active"]),
                 "created_at": iso(r["created"]), "from_config": False, **usage_of(r["name"])} for r in rows]
    return {"user": user, "role": role_of(user), "model_cli_available": bool(shutil.which("mflux-generate-flux2-edit")),
            "stats": {"jobs": totals["total"], "today": totals["today"] or 0, "succeeded": totals["ok"] or 0,
                      "failed": totals["failed"] or 0, "active": totals["active"] or 0,
                      "avg_seconds": round(totals["avg_s"]) if totals["avg_s"] else None},
            "clients": clients,
            "audit": [{"at": iso(r["at"]), "action": r["action"], "target": r["target"], "by": r["by"],
                       "origin": r["origin"]} for r in log]}

@app.post("/admin/api/clients", status_code=201, include_in_schema=False, dependencies=[Depends(same_origin)])
def console_create_client(request: Request, name: str = Form(...), user: str = Depends(console_admin)):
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
    audit("client.created", f"{cid} {name}", user, request)
    # The key is shown this once; only its hash is kept.
    return {"id": cid, "name": name, "api_key": key}

@app.delete("/admin/api/clients/{cid}", status_code=204, include_in_schema=False, dependencies=[Depends(same_origin)])
def console_revoke_client(cid: str, request: Request, user: str = Depends(console_admin)):
    with db() as c:
        row = c.execute("SELECT name FROM clients WHERE id=? AND active=1", (cid,)).fetchone()
        if not row:
            raise HTTPException(404, "Client not found")
        c.execute("UPDATE clients SET active=0 WHERE id=?", (cid,))
    audit("client.revoked", f"{cid} {row['name']}", user, request)

@app.get("/admin/api/jobs", include_in_schema=False)
def console_jobs(user: str = Depends(console_user)):
    """Status only. Prompts and images stay readable only with the client's key."""
    with db() as c:
        rows = c.execute("SELECT * FROM usage ORDER BY created DESC LIMIT 100").fetchall()
    return {"jobs": [{"id": r["job_id"], "client": "console" if r["owner"].startswith(CONSOLE_PREFIX) else r["owner"],
                      "preset": r["preset"], "status": r["status"], "created_at": iso(r["created"]),
                      "seconds": round(r["finished"] - r["created"]) if r["finished"] else None} for r in rows]}

def try_owner(user):
    return CONSOLE_PREFIX + user

@app.get("/admin/api/try", include_in_schema=False)
def console_try_list(user: str = Depends(console_user)):
    with db() as c:
        rows = c.execute("SELECT * FROM jobs WHERE owner=? ORDER BY created DESC LIMIT 30", (try_owner(user),)).fetchall()
    return {"jobs": [{**public_job(r), "created_at": iso(r["created"]),
                      "result": f"/admin/api/try/{r['id']}/image" if r["status"] == "succeeded" else None}
                     for r in rows]}

@app.post("/admin/api/try", status_code=202, include_in_schema=False, dependencies=[Depends(same_origin)])
def console_try(preset: str = Form("custom_edit"), prompt: str = Form(""),
                image: UploadFile | None = File(None), user: str = Depends(console_user)):
    return create_job(try_owner(user), preset, prompt, image)

@app.get("/admin/api/try/{job_id}/image", include_in_schema=False)
def console_try_image(job_id: str, user: str = Depends(console_user)):
    return result_file(job_id, try_owner(user))

@app.delete("/admin/api/try/{job_id}", status_code=204, include_in_schema=False, dependencies=[Depends(same_origin)])
def console_try_delete(job_id: str, user: str = Depends(console_user)):
    delete_job(job_id, try_owner(user))

@app.get("/admin/api/people", include_in_schema=False)
def console_people(user: str = Depends(console_owner)):
    with db() as c:
        rows = c.execute("SELECT * FROM console_users ORDER BY created").fetchall()
    return {"owners": sorted(OWNERS),
            "people": [{"email": r["email"], "role": r["role"], "added_by": r["added_by"],
                        "added_at": iso(r["created"]), "last_seen_at": iso(r["last_seen"])} for r in rows]}

@app.post("/admin/api/people", status_code=201, include_in_schema=False, dependencies=[Depends(same_origin)])
def console_add_person(request: Request, email: str = Form(...), role: str = Form("viewer"),
                       user: str = Depends(console_owner)):
    """Add someone, or change the role of someone already on the list."""
    email = email.strip().lower()
    if not EMAIL.fullmatch(email):
        raise HTTPException(400, "Enter a full email address")
    if role not in ROLES:
        raise HTTPException(400, "Role must be admin or viewer")
    if email in OWNERS:
        raise HTTPException(400, "That email is an owner already (set on the Mac mini)")
    with db() as c:
        before = c.execute("SELECT role FROM console_users WHERE email=?", (email,)).fetchone()
        if before:
            c.execute("UPDATE console_users SET role=? WHERE email=?", (role, email))
        else:
            c.execute("INSERT INTO console_users VALUES (?,?,?,?,NULL)", (email, role, user, time.time()))
    audit("person.role_changed" if before else "person.added", f"{email} as {role}", user, request)
    return {"email": email, "role": role}

@app.delete("/admin/api/people/{email}", status_code=204, include_in_schema=False, dependencies=[Depends(same_origin)])
def console_remove_person(email: str, request: Request, user: str = Depends(console_owner)):
    email = email.strip().lower()
    with db() as c:
        if not c.execute("DELETE FROM console_users WHERE email=?", (email,)).rowcount:
            raise HTTPException(404, "Not on the list")
    audit("person.removed", email, user, request)
