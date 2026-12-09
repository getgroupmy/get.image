"""Single-process GET.IMAGE MVP. Native macOS MFLUX inference."""
import io
import json
import math
import os
import secrets
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.parse
import urllib.request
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
    # Name only what changes. Describing features to keep (for example "grey hairs" or "beard") makes this model
    # exaggerate or add them, even to people who have none. Asking for a new pose or expression ("facing the
    # camera, neutral expression") makes it redraw the face as someone else; that is now only asked for in the first
    # pass, as the owner chose (ID_POSE below), and this text only changes background, light and clothes.
    # The photo is cropped to passport framing first (passport_frame), without the model, and afterwards the real
    # eyes, brows, nose and mouth are put back over the model's (keep_face). Override with GET_IMAGE_PORTRAIT_PROMPT.
    "professional_portrait": os.environ.get("GET_IMAGE_PORTRAIT_PROMPT") or (
        "Make it a studio passport photo: plain white background, soft even front lighting with no shadows on "
        "the face, neat dark clothing. "
        "Do not change the face, head position, expression, age or hair."),
    "white_background": "Replace the background with plain white. Preserve the subject, face, clothing and composition as closely as possible.",
}
# Portraits run the model twice: first only this, because one short instruction is followed far more often
# than the same words inside a longer one (a hand on the face stayed when asked for along with the rest).
UNCOVER_PROMPT = os.environ.get("GET_IMAGE_UNCOVER_PROMPT") or (
    "Remove the hand from the face and out of the picture, and any cap, hat, sunglasses, mask or hair across "
    "the face, showing the whole cheek, jaw and forehead. Change nothing else.")
TWO_PASS = os.environ.get("GET_IMAGE_TWO_PASS", "1") != "0"
# ID look: the first pass also turns the head to face the camera with a neutral, closed-mouth expression. That
# redraws the face, so it no longer looks exactly like the person, and the real features are not put back
# (they would not line up). The owner chose this; GET_IMAGE_ID_POSE=0 keeps the face as photographed instead.
ID_POSE = os.environ.get("GET_IMAGE_ID_POSE", "1") != "0"
ID_POSE_PROMPT = os.environ.get("GET_IMAGE_ID_POSE_PROMPT") or (
    " Turn the head to face the camera straight on, eyes open looking into the camera, with a calm neutral "
    "expression and the mouth closed.")
# Model settings; change them in ~/.config/get-image/env on the Mac mini. 8-bit keeps more of the
# person's detail than 4-bit; the 4B model fits in memory either way on a 24 GB Mac mini.
QUANTIZE = os.environ.get("GET_IMAGE_QUANTIZE", "8")
STEPS = os.environ.get("GET_IMAGE_STEPS", "4")
# Models get.image can run; the console shows a model picker only when there is more than one.
MODELS = {
    "flux2-klein-4b": {"label": "FLUX.2 Klein 4B", "edit": "mflux-generate-flux2-edit",
                       "generate": "mflux-generate-flux2", "steps": STEPS, "quantize": QUANTIZE, "faces": True},
}
DEFAULT_MODEL = os.environ.get("GET_IMAGE_MODEL", "flux2-klein-4b")
if DEFAULT_MODEL not in MODELS:
    DEFAULT_MODEL = "flux2-klein-4b"
# Face training (LoRA) settings. Training runs on the base (undistilled) model; the result is used with the 4B model.
TRAIN_MODEL = os.environ.get("GET_IMAGE_TRAIN_MODEL", "flux2-klein-base-4b")
TRAIN_STEPS = int(os.environ.get("GET_IMAGE_TRAIN_STEPS", "1000"))
TRAIN_RESOLUTION = int(os.environ.get("GET_IMAGE_TRAIN_RESOLUTION", "768"))
TRAIN_HOURS = float(os.environ.get("GET_IMAGE_TRAIN_HOURS", "14"))
LORA_SCALE = os.environ.get("GET_IMAGE_LORA_SCALE", "1.0")
MIN_FACE_PHOTOS, MAX_FACE_PHOTOS = 10, 60
FACE_PORTRAIT = ("Studio headshot photo of {token}: facing the camera straight on, eyes open and looking into the lens, "
                 "neutral expression, plain white background, soft even front lighting, neat dark clothing.")
TRAIN_CANCEL = threading.Event()
# Hosts get.image may call back when a job finishes. A leading dot allows any subdomain. Callbacks go only to
# these hosts over HTTPS, so a leaked app key cannot make the Mac mini call into the home network.
CALLBACK_HOSTS = [h.strip().lower() for h in os.environ.get("GET_IMAGE_CALLBACK_HOSTS", ".supabase.co").split(",") if h.strip()]
CALLBACK_DELAYS = (0, 10, 60, 300)  # seconds before each try
# A portrait can be redone with a short comment from the person ("lighter shirt"). get.image writes the
# instruction, so improving the wording here improves every app at once. A second image sent with a portrait
# is accepted but not given to the model: it copied the face from it, so a wrong earlier result kept coming back.
KEEP_FACE = " Do not change any facial features."
MAX_COMMENT = 200
FEEDBACK_DAYS = 180  # feedback is text only and is deleted after this
STUDY_DAYS = 90  # study photos are deleted after this
STUDY_PER_SUBJECT = 50
SUBJECT = re.compile(r"[A-Za-z0-9_-]{16,128}")  # an app's opaque id for a person, e.g. a salted hash
TRAIN_PAUSE = threading.Event()  # set when an image job arrives during training: training stops and resumes later
PORTRAIT_SIZE = (896, 1152)  # 7:9, like a 35x45 mm photo
SQUARE_SIZE = (1024, 1024)
STOP = threading.Event()
KEYS = {}
MAX_ACTIVE_JOBS = 10
CURRENT = None  # the running model process, so shutdown can stop it
WORKER = None  # the worker thread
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
    "study.view": "See study photos people agreed to share",
}
ROLES = {
    "owner": {"perms": set(PERMISSIONS), "label": "Owner: everything, including console users and updates"},
    "admin": {"perms": set(PERMISSIONS) - {"users.manage", "system.update", "study.view"},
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
    purge_study()
    try:
        system.note_startup()
    except Exception:  # noqa: BLE001 - the change log must never stop the service
        pass
    with db() as c:
        interrupted = [r["id"] for r in c.execute("SELECT id FROM jobs WHERE status='running'")]
        c.execute("UPDATE jobs SET status='failed', prompt='', error='Cut off by a restart' WHERE status='running'")
        c.execute("UPDATE usage SET status='failed', finished=? WHERE status='running'", (time.time(),))
    # Jobs cut off by a crash or restart must not leave user uploads on disk.
    for job_id in interrupted:
        shutil.rmtree(path_for(job_id), ignore_errors=True)
        send_callback(job_id)
    # Training cut off by a restart or update goes back in the queue and resumes from its last checkpoint.
    with db() as c:
        c.execute("UPDATE faces SET status='queued', error=NULL WHERE status='training'")

def add_columns(c, table, columns):
    have = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
    for name, decl in columns.items():
        if name not in have:
            c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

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
        add_columns(c, "jobs", {"seed": "INTEGER", "model": "TEXT", "face": "TEXT", "recipe": "TEXT",
                                "starred": "INTEGER NOT NULL DEFAULT 0", "error": "TEXT",
                                "callback": "TEXT"})
        # Faces trained from a console user's own photos. Photos and the trained add-on stay on this Mac.
        # What people thought of a result: kept or not, and their comment. No image, no prompt.
        c.execute("CREATE TABLE IF NOT EXISTS feedback (job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, preset TEXT NOT NULL, kept INTEGER NOT NULL, comment TEXT, created REAL NOT NULL)")
        c.execute("DELETE FROM feedback WHERE created < ?", (time.time() - FEEDBACK_DAYS * 86400,))
        # Photos people agreed to share to improve portraits (real portrait and result), kept STUDY_DAYS.
        c.execute("CREATE TABLE IF NOT EXISTS study (id TEXT PRIMARY KEY, job_id TEXT NOT NULL, owner TEXT NOT NULL, subject TEXT NOT NULL, preset TEXT NOT NULL, kept INTEGER NOT NULL, comment TEXT, consent_version TEXT, created REAL NOT NULL)")
        c.execute("CREATE TABLE IF NOT EXISTS faces (id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, token TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, trained REAL, progress REAL NOT NULL DEFAULT 0, error TEXT)")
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

def run_model(cmd, cwd, timeout=900, cancel=None, tick=None, log=None):
    """Run the model CLI, stopping it if the service shuts down, the time runs out or cancel is set."""
    global CURRENT
    out = open(log, "ab") if log else subprocess.DEVNULL
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT if log else subprocess.DEVNULL)
    finally:
        if log:
            out.close()
    CURRENT = proc
    try:
        deadline = time.monotonic() + timeout
        next_tick = time.monotonic() + 30
        while proc.poll() is None:
            timed_out = time.monotonic() > deadline
            if STOP.is_set() or timed_out or (cancel is not None and cancel()):
                proc.kill()
                proc.wait()
                raise TimeoutError("Model run timed out") if timed_out else RuntimeError("Model run interrupted")
            if tick and time.monotonic() > next_tick:
                tick()
                next_tick = time.monotonic() + 30
            STOP.wait(0.5)
    finally:
        CURRENT = None
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)

def job_prompt(row, model, face):
    """The prompt the model sees: preset text for the model, plus the trained face's name if one is used."""
    preset, prompt = row["preset"], row["prompt"]
    if preset == "face_portrait":
        return FACE_PORTRAIT.format(token=face["token"])
    if face is not None:
        prompt += f" The person is {face['token']}."
    return prompt

FACE_MODEL = Path(__file__).with_name("models") / "face_detection_yunet_2023mar.onnx"  # OpenCV Zoo YuNet, MIT

def find_face(rgb):
    """(eye centre x, eye centre y, face box height, head tilt in degrees) of the largest face, or None.
    YuNet, then a Haar fallback (which gives no tilt)."""
    import cv2
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if FACE_MODEL.exists():
        detector = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", (bgr.shape[1], bgr.shape[0]), 0.6)
        _, faces = detector.detect(bgr)
        if faces is not None and len(faces):
            f = max(faces, key=lambda f: f[2] * f[3])
            (lx, ly), (rx, ry) = sorted([(f[4], f[5]), (f[6], f[7])])  # eyes, left to right in the image
            return (lx + rx) / 2, (ly + ry) / 2, f[3], math.degrees(math.atan2(ry - ly, rx - lx))
    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    found = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml").detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=4, minSize=(max(24, min(gray.shape) // 12),) * 2)
    if len(found) == 0:
        return None
    x, y, w, h = max(found, key=lambda f: f[2] * f[3])
    return x + w / 2, y + 0.42 * h, 1.1 * h, 0.0  # Haar boxes are tighter and their eyes sit about 42% down

FACE_FILL = float(os.environ.get("GET_IMAGE_FACE_FILL", "0.55"))  # face box / photo height; 0.40 is head and shoulders

def passport_frame(im):
    """Crop a photo to passport framing around its largest face: eyes level, head and top of the shoulders, eyes
    about 45% from the top, 7:9 like a 35x45 mm passport photo. Real pixels only; white fills any part outside the photo. None when no face is found."""
    import numpy as np
    rgb = np.asarray(im.convert("RGB"))
    face = find_face(rgb)
    if face is None:
        return None
    eye_x, eye_y, face_h, tilt = face
    im = im.convert("RGB")
    if 1 <= abs(tilt) <= 30:  # level the eyes by turning the whole photo about them; the face itself is not redrawn
        im = im.rotate(tilt, resample=Image.Resampling.BICUBIC, center=(eye_x, eye_y), fillcolor="white")
    # Passport rules (ICAO, 35x45 mm): chin to crown 70-80% of the height, eyes a little above the middle.
    # The detector's face box runs from about the brows to the chin, about 3/4 of chin to crown.
    height = face_h / FACE_FILL
    width = height * PORTRAIT_SIZE[0] / PORTRAIT_SIZE[1]
    top = eye_y - 0.45 * height
    left = eye_x - width / 2
    box = tuple(round(float(v)) for v in (left, top, left + width, top + height))
    out = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white")
    out.paste(im.crop((max(box[0], 0), max(box[1], 0), min(box[2], im.width), min(box[3], im.height))),
              (max(-box[0], 0), max(-box[1], 0)))
    return out.resize(PORTRAIT_SIZE, Image.Resampling.LANCZOS)

def face_points(rgb):
    """YuNet's five points of the largest face (eyes left to right in the image, nose, mouth corners), or None."""
    import cv2
    import numpy as np
    if not FACE_MODEL.exists():
        return None
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    detector = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", (bgr.shape[1], bgr.shape[0]), 0.6)
    _, faces = detector.detect(bgr)
    if faces is None or not len(faces):
        return None
    f = max(faces, key=lambda f: f[2] * f[3])
    pts = np.array(f[4:14], dtype=np.float32).reshape(5, 2)
    if pts[0, 0] > pts[1, 0]:
        pts[[0, 1]] = pts[[1, 0]]
    if pts[3, 0] > pts[4, 0]:
        pts[[3, 4]] = pts[[4, 3]]
    return pts

COVER_DIFF = 45  # mean grey difference (0-255) above which a covering was taken off, not just redrawn

def keep_face(before, after):
    """Put the real eyes, brows, nose and mouth from the photo the model was given back over the model's result,
    lined up on the face points and blended at a soft edge, in the model's light. The model can then
    change the hand, clothes and background without changing who the person is. The result as it is when either
    face is not found or the two do not line up."""
    import cv2
    import numpy as np
    src, dst = np.asarray(before.convert("RGB")), np.asarray(after.convert("RGB"))
    a, b = face_points(src), face_points(dst)
    if a is None or b is None:
        return after
    m, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.LMEDS)
    if m is None:
        return after
    scale = float(np.hypot(m[0, 0], m[1, 0]))
    d = float(np.linalg.norm(b[1] - b[0]))  # eye distance in the result
    moved = np.hstack([a, np.ones((5, 1), np.float32)]) @ m.T
    if not 0.85 <= scale <= 1.15 or float(np.abs(moved - b).max()) > 0.2 * d:
        return after  # the model moved the face too much to line up
    warped = cv2.warpAffine(src, m, (dst.shape[1], dst.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    eyes, mouth = b[:2].mean(axis=0), b[3:].mean(axis=0)
    top, bottom = eyes[1] - 0.5 * d, mouth[1] + 0.3 * d  # brows to below the lips
    mask = np.zeros(dst.shape[:2], np.float32)
    angle = float(np.degrees(np.arctan2(b[1, 1] - b[0, 1], b[1, 0] - b[0, 0])))
    cv2.ellipse(mask, (round(float(eyes[0] + mouth[0]) / 2), round(float(top + bottom) / 2)),
                (round(0.85 * d), round(float(bottom - top) / 2)), angle, 0, 360, 1.0, -1)
    # Where the photo had something over the features (sunglasses, a mask, a cap's shadow) and the model took it
    # off, the two differ a lot: keep the model's eyes or mouth there, rather than putting the cover back.
    split = round(float(eyes[1] + b[2, 1]) / 2)  # between the eyes and the nose tip
    grey = lambda rgb: cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    diff = np.abs(grey(warped) - grey(dst))
    for part in (np.s_[:split], np.s_[split:]):
        inside = mask[part] > 0
        if inside.any() and float(diff[part][inside].mean()) > COVER_DIFF:
            mask[part] = 0
    if not mask.any():
        return after
    mask = cv2.GaussianBlur(mask, (0, 0), 0.12 * d)[..., None]
    # The real features in the model's light: take the fine detail (shapes, eyes, brows, lips, skin) from the
    # photo and the smooth light and colour from the result, so the model's even studio light replaces the
    # photo's shadows without the features changing.
    lin = lambda rgb: (rgb.astype(np.float32) / 255) ** 2.2
    light = lambda x: cv2.GaussianBlur(x, (0, 0), 0.15 * d) + 1e-3
    w, t = lin(warped), lin(dst)
    # Only a gentle change of light: a strong one lightens dark features such as brows into speckles.
    relit = np.clip(w * np.clip(light(t) / light(w), 0.75, 1.6), 0, 1)
    out = relit * mask + t * (1 - mask)
    return Image.fromarray((out ** (1 / 2.2) * 255).round().astype(np.uint8))

SHADOW_LIFT = float(os.environ.get("GET_IMAGE_SHADOW_LIFT", "0.6"))  # 0 leaves shadows, 1 evens them out

def lift_shadows(im):
    """Even out what shadow is left on the face with real pixels: estimate the light falling on the face (its
    brightness with small dark details such as eyes and brows closed over, then blurred) and brighten each colour
    by the same factor where that light is weaker than on the well-lit skin. Detail and skin colour are kept."""
    import cv2
    import numpy as np
    rgb = np.asarray(im.convert("RGB"))
    pts = face_points(rgb)
    if pts is None or SHADOW_LIFT <= 0:
        return im
    d = float(np.linalg.norm(pts[1] - pts[0]))
    eyes, mouth = pts[:2].mean(axis=0), pts[3:].mean(axis=0)
    top, bottom = eyes[1] - 0.9 * d, mouth[1] + 0.8 * d  # forehead to chin
    mask = np.zeros(rgb.shape[:2], np.float32)
    angle = float(np.degrees(np.arctan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0])))
    cv2.ellipse(mask, (round(float(eyes[0] + mouth[0]) / 2), round(float(top + bottom) / 2)),
                (round(1.15 * d), round(float(bottom - top) / 2)), angle, 0, 360, 1.0, -1)
    lin = (rgb.astype(np.float32) / 255) ** 2.2
    lum = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    size = max(3, int(0.25 * d) | 1)
    lum_light = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    lum_light = cv2.GaussianBlur(lum_light, (0, 0), 0.06 * d)
    lit = float(np.percentile(lum_light[mask > 0], 80))  # the well-lit skin
    gain = np.clip(lit / np.maximum(lum_light, 1e-4), 1, 1.8)  # more burns out the skin and shows noise
    gain = 1 + (gain - 1) * cv2.GaussianBlur(mask, (0, 0), 0.15 * d) * SHADOW_LIFT
    out = np.clip(lin * gain[..., None], 0, 1) ** (1 / 2.2)
    return Image.fromarray((out * 255).round().astype(np.uint8))

def run_job(row):
    directory = path_for(row["id"])
    model = row["model"] if row["model"] in MODELS else DEFAULT_MODEL  # jobs queued for a removed model
    spec = MODELS[model]
    face = None
    if row["face"]:
        with db() as c:
            face = c.execute("SELECT * FROM faces WHERE id=?", (row["face"],)).fetchone()
        if face is None or not (face_dir(face["id"]) / "lora.safetensors").exists():
            raise RuntimeError("The face is no longer trained")
    editing = row["preset"] not in ("generate", "face_portrait")
    width, height = PORTRAIT_SIZE if row["preset"] in ("professional_portrait", "face_portrait") else SQUARE_SIZE
    seed = row["seed"] if row["seed"] is not None else secrets.randbelow(2**31)
    cmd = [spec["edit"] if editing else spec["generate"], "--model", model, "--quantize", spec["quantize"],
           "--steps", spec["steps"], "--seed", str(seed), "--prompt=" + job_prompt(row, model, face),
           "--width", str(width), "--height", str(height),
           "--low-ram", "--no-exif", "--output", str(directory / "raw.png")]
    if face is not None:
        cmd.extend(["--lora", str(face_dir(face["id"]) / "lora.safetensors"), LORA_SCALE])
    if editing:
        cmd.extend(["--image-paths", str(directory / "input.png")])
        if (directory / "ref.png").exists():
            cmd.append(str(directory / "ref.png"))
    # The first run of a model downloads its weights, so allow an hour.
    if row["preset"] == "professional_portrait":
        with Image.open(directory / "input.png") as im:
            framed = passport_frame(im)
        if framed is not None:
            framed.save(directory / "input.png", format="PNG")
    if row["preset"] == "professional_portrait":
        swap = {str(directory / "raw.png"): str(directory / "uncovered.png")}
        first = UNCOVER_PROMPT.replace(" Change nothing else.", ID_POSE_PROMPT) if ID_POSE else UNCOVER_PROMPT
        uncover = ["--prompt=" + first if a.startswith("--prompt=") else swap.get(a, a) for a in cmd]
        if TWO_PASS:
            run_model(uncover, directory, timeout=3600, log=directory / "model.log")
            with Image.open(directory / "uncovered.png") as im:
                ImageOps.fit(im.convert("RGB"), PORTRAIT_SIZE, method=Image.Resampling.LANCZOS).save(
                    directory / "studio_in.png", format="PNG")
            cmd = [str(directory / "studio_in.png") if a == str(directory / "input.png") else a for a in cmd]
        else:
            cmd = [a.replace("--prompt=", "--prompt=" + first.replace(" Change nothing else.", "") + " ", 1)
                   if a.startswith("--prompt=") else a for a in cmd]
    run_model(cmd, directory, timeout=3600, log=directory / "model.log")
    with Image.open(directory / "raw.png") as im:
        out = im.convert("RGB")
        if row["preset"] in ("professional_portrait", "face_portrait"):
            out = ImageOps.fit(out, PORTRAIT_SIZE, method=Image.Resampling.LANCZOS)
        if row["preset"] == "professional_portrait":
            if ID_POSE:  # the head moved: frame it again; the real features would not line up, so they stay out
                out = passport_frame(out) or out
            else:
                with Image.open(directory / "input.png") as before:
                    out = keep_face(ImageOps.fit(before.convert("RGB"), PORTRAIT_SIZE, method=Image.Resampling.LANCZOS), out)
            out = lift_shadows(out)
        out.save(directory / "output.png", format="PNG")
    # Discard the raw model output and original upload after processing.
    (directory / "raw.png").unlink(missing_ok=True)
    (directory / "uncovered.png").unlink(missing_ok=True)
    (directory / "studio_in.png").unlink(missing_ok=True)
    (directory / "input.png").unlink(missing_ok=True)
    (directory / "ref.png").unlink(missing_ok=True)
    (directory / "model.log").unlink(missing_ok=True)

def explain_failure(row, error, log):
    """A short, prompt-free reason for a failed job, shown in the console."""
    model = row["model"] if row["model"] in MODELS else DEFAULT_MODEL
    if isinstance(error, FileNotFoundError):
        return f'{MODELS[model]["label"]} is not installed on this Mac. In Terminal: uv tool install --upgrade "mflux>=0.24"'
    if isinstance(error, TimeoutError):
        return "The model took longer than an hour. The first run downloads the model; try again once it has finished."
    try:
        text = log.read_text(errors="replace")[-20000:]
    except OSError:
        text = ""
    if row["prompt"]:
        text = text.replace(row["prompt"], "[prompt]")
    low = text.lower()
    if "gated" in low or "401 client error" in low or "access to model" in low or "403 client error" in low:
        return ("The model download needs a Hugging Face account. Accept the licence on the model's Hugging Face page, "
                "then on the Mac mini run: uvx --from huggingface_hub hf auth login")
    if "out of memory" in low or "outofmemory" in low or "memoryerror" in low or "insufficient memory" in low:
        return "The Mac ran out of memory. Close other apps, or set a lower quantize in the env file."
    if "no space left" in low:
        return "The Mac's disk is full."
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith(("Traceback", "File ", "^"))]
    return ("The model stopped: " + lines[-1])[:300] if lines else "The model stopped without saying why."

# --- face training --------------------------------------------------------------------

def face_dir(face_id):
    return ROOT / "faces" / face_id

def face_photos(face_id):
    data = face_dir(face_id) / "data"
    return sorted(p.stem for p in data.glob("*.png")) if data.exists() else []

def claim_training():
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT * FROM faces WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
        if row:
            c.execute("UPDATE faces SET status='training', error=NULL WHERE id=?", (row["id"],))
        return row

def training_config(face_id, photos):
    """An mflux-train config for a LoRA on FLUX.2 Klein 4B (5 double and 20 single blocks)."""
    directory = face_dir(face_id)
    epochs = 20 * max(1, -(-TRAIN_STEPS // (20 * photos)))  # a multiple of 20, so the 20th checkpoint is the last step
    total = epochs * photos
    def target(path, end):
        return {"module_path": path, "blocks": {"start": 0, "end": end}, "rank": 16}
    double = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out", "attn.add_q_proj", "attn.add_k_proj",
              "attn.add_v_proj", "attn.to_add_out", "ff.linear_in", "ff.linear_out", "ff_context.linear_in",
              "ff_context.linear_out"]
    return total, {
        "model": TRAIN_MODEL, "data": str(directory / "data"), "seed": 42, "steps": 40, "guidance": 1.0,
        "quantize": 8, "low_ram": True, "gradient_checkpointing": True, "max_resolution": TRAIN_RESOLUTION,
        "training_loop": {"num_epochs": epochs, "batch_size": 1, "timestep_low": 0, "timestep_high": 40},
        "optimizer": {"name": "AdamW", "learning_rate": 1e-4},
        "checkpoint": {"output_path": str(directory / "train"), "save_frequency": total // 20},
        "lora_layers": {"targets": [target(f"transformer_blocks.{{block}}.{m}", 5) for m in double] + [
            target("single_transformer_blocks.{block}.attn.to_qkv_mlp_proj", 20),
            target("single_transformer_blocks.{block}.attn.to_out", 20)]},
    }

def latest_checkpoint(face_id):
    found = sorted(face_dir(face_id).joinpath("train").rglob("*_checkpoint.zip"))
    return found[-1] if found else None

def run_training(face):
    """Train, or resume the face's last run from its newest checkpoint (after a restart or update)."""
    import zipfile
    face_id = face["id"]
    directory = face_dir(face_id)
    resume = latest_checkpoint(face_id) if (directory / "train.json").exists() else None
    if resume is None:
        shutil.rmtree(directory / "train", ignore_errors=True)
        total, config = training_config(face_id, len(face_photos(face_id)))
        (directory / "train.json").write_text(json.dumps(config, indent=1))
        cmd = ["mflux-train", "--config", str(directory / "train.json")]
    else:
        total = json.loads((directory / "train.json").read_text())["checkpoint"]["save_frequency"] * 20
        cmd = ["mflux-train", "--resume", str(resume)]
    def tick():
        found = sorted(directory.joinpath("train").rglob("*_checkpoint.zip"))
        for old in found[:-2]:  # keep the newest two; the others only take disk space
            old.unlink(missing_ok=True)
        if found:
            done = int(found[-1].name.split("_")[0])
            with db() as c:
                c.execute("UPDATE faces SET progress=? WHERE id=?", (min(done / total, 0.99), face_id))
    TRAIN_CANCEL.clear()
    TRAIN_PAUSE.clear()
    checked = [0.0]
    def should_stop():
        """Stop for the Stop button, or pause when an image job is waiting: images go first."""
        if TRAIN_CANCEL.is_set():
            return True
        if time.monotonic() - checked[0] > 5:
            checked[0] = time.monotonic()
            with db() as c:
                if c.execute("SELECT 1 FROM jobs WHERE status='queued' LIMIT 1").fetchone():
                    TRAIN_PAUSE.set()
        return TRAIN_PAUSE.is_set()
    finished = True
    try:
        run_model(cmd, directory, timeout=TRAIN_HOURS * 3600, cancel=should_stop, tick=tick, log=directory / "train.log")
        latest = latest_checkpoint(face_id)
        if latest is None or int(latest.name.split("_")[0]) < total:
            raise RuntimeError("Training stopped before the last step")
        with zipfile.ZipFile(latest) as z:
            name = next(n for n in z.namelist() if n.endswith("_adapter.safetensors"))
            with z.open(name) as src, open(directory / "lora.new", "wb") as dst:
                shutil.copyfileobj(src, dst)
        os.replace(directory / "lora.new", directory / "lora.safetensors")
        with db() as c:
            c.execute("UPDATE faces SET status='ready', progress=1, trained=?, error=NULL WHERE id=?", (time.time(), face_id))
    except Exception:  # noqa: BLE001 - any failure is reported on the face
        if STOP.is_set() and not TRAIN_CANCEL.is_set():
            finished = False  # get.image is shutting down: keep the checkpoints, the next start resumes
            return
        if TRAIN_PAUSE.is_set() and not TRAIN_CANCEL.is_set():
            finished = False  # an image job is waiting: it runs first, then training resumes from its checkpoint
            with db() as c:
                c.execute("UPDATE faces SET status='queued' WHERE id=?", (face_id,))
            return
        error = "Stopped" if TRAIN_CANCEL.is_set() else \
            "Training did not finish. The Mac may have run out of memory; see train.log on the Mac mini."
        with db() as c:
            c.execute("UPDATE faces SET status='failed', error=? WHERE id=?", (error, face_id))
    finally:
        (directory / "lora.new").unlink(missing_ok=True)
        if finished:
            shutil.rmtree(directory / "train", ignore_errors=True)
            (directory / "train.json").unlink(missing_ok=True)

# --- callbacks: tell the app when its job has finished -------------------------------

def check_callback(url):
    if not url:
        return None
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    allowed = any(host == h or (h.startswith(".") and host.endswith(h)) for h in CALLBACK_HOSTS)
    if len(url) > 500 or parts.scheme != "https" or parts.username or parts.password or parts.port not in (None, 443) or not allowed:
        raise HTTPException(400, "callback_url must be https on an allowed host: " + (", ".join(CALLBACK_HOSTS) or "none"))
    return url

def signing_secret(application):
    """Callbacks are signed with the SHA-256 of the app's key, so the app can check them without a new secret."""
    if application in KEYS:
        return key_hash(KEYS[application])
    with db() as c:
        row = c.execute("SELECT key_hash FROM clients WHERE name=?", (application,)).fetchone()
    return row["key_hash"] if row else None

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def post_callback(url, body, headers):
    """One delivery attempt; True on a 2xx answer."""
    opener = urllib.request.build_opener(_NoRedirect)
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with opener.open(request, timeout=10) as r:
            return 200 <= r.status < 300
    except Exception:  # noqa: BLE001 - any failure is retried
        return False

def send_callback(job_id):
    """If the job asked for a callback, POST its status there in the background, retrying a few times."""
    with db() as c:
        row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None or not row["callback"]:
        return
    secret = signing_secret(row["owner"])
    if secret is None:
        return
    body = json.dumps({"event": "job.finished", **public_job(row), "finished_at": iso(time.time())}).encode()
    def deliver():
        for delay in CALLBACK_DELAYS:
            if delay and STOP.wait(delay):
                return
            stamp = str(int(time.time()))
            signature = hmac.new(secret.encode(), stamp.encode() + b"." + body, hashlib.sha256).hexdigest()
            if post_callback(row["callback"], body, {"Content-Type": "application/json", "User-Agent": "get.image",
                                                     "X-GetImage-Timestamp": stamp,
                                                     "X-GetImage-Signature": "sha256=" + signature}):
                break
        with db() as c:  # the URL may carry a token, so it is not kept once used
            c.execute("UPDATE jobs SET callback=NULL WHERE id=?", (job_id,))
    threading.Thread(target=deliver, daemon=True).start()

def study_dir(study_id):
    return ROOT / "study" / study_id

def purge_study():
    """Delete study photos older than STUDY_DAYS."""
    with db() as c:
        old = [r["id"] for r in c.execute("SELECT id FROM study WHERE created < ?", (time.time() - STUDY_DAYS * 86400,))]
        c.execute("DELETE FROM study WHERE created < ?", (time.time() - STUDY_DAYS * 86400,))
    for study_id in old:
        shutil.rmtree(study_dir(study_id), ignore_errors=True)

def delete_study(owner_name, subject):
    with db() as c:
        ids = [r["id"] for r in c.execute("SELECT id FROM study WHERE owner=? AND subject=?", (owner_name, subject))]
        c.execute("DELETE FROM study WHERE owner=? AND subject=?", (owner_name, subject))
    for study_id in ids:
        shutil.rmtree(study_dir(study_id), ignore_errors=True)
    return len(ids)

def worker():
    purge_due = [time.monotonic() + 3600]
    while not STOP.is_set():
        if time.monotonic() > purge_due[0]:
            purge_due[0] = time.monotonic() + 3600
            purge_study()
        row = claim()
        if not row:
            face = claim_training()
            if face:
                run_training(face)
            else:
                STOP.wait(1)
            continue
        status, reason = "succeeded", None
        try:
            run_job(row)
        except Exception as e:  # noqa: BLE001 - the job fails, the worker carries on
            status = "failed"
            reason = explain_failure(row, e, path_for(row["id"]) / "model.log")
            print(f"job {row['id']} failed: {reason}", flush=True)
            shutil.rmtree(path_for(row["id"]), ignore_errors=True)
        with db() as c:
            c.execute("UPDATE jobs SET status=?, prompt='', error=? WHERE id=?", (status, reason, row["id"]))
            c.execute("UPDATE usage SET status=?, finished=? WHERE job_id=?", (status, time.time(), row["id"]))
        send_callback(row["id"])

@asynccontextmanager
async def lifespan(app):
    initialize()
    global WORKER
    STOP.clear()
    WORKER = threading.Thread(target=worker, daemon=True)
    WORKER.start()
    yield
    stop_work()

def stop_work():
    """Stop the worker and any model run (training keeps its checkpoints and resumes on the next start)."""
    STOP.set()
    proc = CURRENT
    if proc is not None and proc.poll() is None:
        proc.kill()
    if WORKER is not None:
        WORKER.join(timeout=20)

app = FastAPI(title="GET.IMAGE", version="0.1.0", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok", "model_cli_available": bool(shutil.which("mflux-generate-flux2-edit")), "model": DEFAULT_MODEL,
            "models": list(MODELS)}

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

def clean_comment(text):
    """A person's short request, as one line of plain text."""
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in (text or "")).split())
    if len(text) > MAX_COMMENT:
        raise HTTPException(400, f"comment: up to {MAX_COMMENT} characters")
    return text

def create_job(application, preset, prompt, image, reference=None, model=None, face=None, callback=None, comment=""):
    """reference: an optional second image the instructions can refer to (custom edits only).
    model and face (a trained face row) are console options; the public API uses the default model."""
    model = model or DEFAULT_MODEL
    if model not in MODELS:
        raise HTTPException(400, "Unknown model")
    if preset not in (*PRESETS, "custom_edit", "generate") and not (preset == "face_portrait" and face is not None):
        raise HTTPException(400, "Unknown preset" if preset != "face_portrait" else "Choose a trained face")
    if face is not None and not MODELS[model]["faces"]:
        raise HTTPException(400, "Trained faces do not work with this model")
    if len(prompt) > 1500:
        raise HTTPException(400, "Prompt too long")
    recipe = prompt.strip() if preset in ("custom_edit", "generate") else ""
    comment = clean_comment(comment)
    if comment and preset != "professional_portrait":
        raise HTTPException(400, "A comment works only with professional_portrait; use prompt for your own edits")
    if preset in PRESETS:
        prompt = PRESETS[preset]
        if preset == "professional_portrait" and comment:
            prompt += f' The person asked for this change, which comes before anything above: "{comment}".' + KEEP_FACE
    elif preset == "face_portrait":
        prompt = ""
    elif not prompt.strip():
        raise HTTPException(400, "Prompt required")
    if (preset in ("generate", "face_portrait")) != (image is None):
        raise HTTPException(400, "An input image is required only for editing")
    if reference is not None and preset not in ("custom_edit", "professional_portrait"):
        raise HTTPException(400, "A second image works only with custom_edit or professional_portrait")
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
        if reference is not None and preset != "professional_portrait":  # see KEEP_FACE above
            save_upload(reference, directory / "ref.png")
        with db() as c:
            c.execute("BEGIN IMMEDIATE")
            if active_jobs(application, c) >= MAX_ACTIVE_JOBS:
                raise HTTPException(429, "Application queue full")
            now = time.time()
            c.execute("INSERT INTO jobs (id, owner, preset, prompt, status, created, seed, model, face, recipe, callback) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                      (job_id, application, preset, prompt, "queued", now, secrets.randbelow(2**31), model,
                       face["id"] if face is not None else None,
                       recipe if application.startswith(CONSOLE_PREFIX) else None, callback))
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
def submit(preset: str = Form("custom_edit"), prompt: str = Form(""), callback_url: str = Form(""),
           comment: str = Form(""), image: UploadFile | None = File(None), reference: UploadFile | None = File(None),
           application: str = Depends(owner)):
    """callback_url (optional): get.image POSTs the finished job's status there, signed; see the README.
    reference (optional): a second image, e.g. the current portrait to keep its look.
    comment (optional, professional_portrait): the person's own short request, up to 200 characters."""
    return create_job(application, preset, prompt, image, reference=reference,
                      callback=check_callback(callback_url.strip()), comment=comment)

@app.get("/v1/jobs/{job_id}")
def status(job_id: str, application: str = Depends(owner)):
    return public_job(get_owned(job_id, application))

@app.get("/v1/jobs/{job_id}/image")
def result(job_id: str, application: str = Depends(owner)):
    return result_file(job_id, application)

@app.post("/v1/jobs/{job_id}/feedback")
def feedback(job_id: str, kept: bool = Form(...), comment: str = Form(""), application: str = Depends(owner)):
    """Whether the person kept the result, and what they said. Works after the job is deleted. Text only."""
    comment = " ".join("".join(ch if ch.isprintable() else " " for ch in comment).split())
    if len(comment) > 500:
        raise HTTPException(400, "comment: up to 500 characters")
    with db() as c:
        row = c.execute("SELECT preset FROM usage WHERE job_id=? AND owner=?", (job_id, application)).fetchone()
        if not row:
            raise HTTPException(404, "Job not found")
        c.execute("INSERT INTO feedback VALUES (?,?,?,?,?,?) ON CONFLICT(job_id) DO UPDATE SET kept=excluded.kept, "
                  "comment=excluded.comment, created=excluded.created",
                  (job_id, application, row["preset"], int(kept), comment or None, time.time()))
    return {"ok": True}

@app.post("/v1/study", status_code=201)
def study_add(job_id: str = Form(...), subject: str = Form(...), consent: str = Form(""), consent_version: str = Form(""),
              kept: bool = Form(...), comment: str = Form(""), original: UploadFile = File(...), result: UploadFile = File(...),
              application: str = Depends(owner)):
    """Photos a person agreed to share to improve portraits. consent must be "true": the app asked this person
    for this use. subject is the app's opaque id for the person (e.g. a salted hash), never a name or phone."""
    try:
        if consent != "true":
            raise HTTPException(400, "consent=true is required: only send photos of people who agreed to this use")
        if not SUBJECT.fullmatch(subject):
            raise HTTPException(400, "subject: 16-128 letters, digits, - or _ (an opaque id such as a salted hash)")
        comment = " ".join("".join(ch if ch.isprintable() else " " for ch in comment).split())
        if len(comment) > 500 or len(consent_version) > 40:
            raise HTTPException(400, "comment: up to 500 characters; consent_version: up to 40")
        with db() as c:
            job = c.execute("SELECT preset FROM usage WHERE job_id=? AND owner=?", (job_id, application)).fetchone()
            count = c.execute("SELECT COUNT(*) FROM study WHERE owner=? AND subject=?", (application, subject)).fetchone()[0]
        if not job:
            raise HTTPException(404, "Job not found")
        if count >= STUDY_PER_SUBJECT:
            raise HTTPException(429, f"Up to {STUDY_PER_SUBJECT} study entries per subject")
        study_id = uuid.uuid4().hex
        directory = study_dir(study_id)
        directory.mkdir(mode=0o700, parents=True)
        try:
            save_upload(original, directory / "original.png")
            save_upload(result, directory / "result.png")
            with db() as c:
                c.execute("INSERT INTO study VALUES (?,?,?,?,?,?,?,?,?)", (study_id, job_id, application, subject, job["preset"],
                          int(kept), comment or None, consent_version or None, time.time()))
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
    finally:
        original.file.close()
        result.file.close()
    return {"id": study_id, "delete_after_days": STUDY_DAYS}

@app.delete("/v1/study")
def study_delete(subject: str, application: str = Depends(owner)):
    """Delete everything kept for this person, e.g. when their account is erased."""
    if not SUBJECT.fullmatch(subject):
        raise HTTPException(400, "Invalid subject")
    return {"deleted": delete_study(application, subject)}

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
        faces = {f["id"]: f["name"] for f in c.execute("SELECT id, name FROM faces WHERE owner=?", (try_owner(user),))}
    return {"jobs": [{**public_job(r), "created_at": iso(r["created"]),
                      "result": f"/admin/api/try/{r['id']}/image" if r["status"] == "succeeded" else None,
                      "model": r["model"] or DEFAULT_MODEL, "face": r["face"], "face_name": faces.get(r["face"]),
                      "prompt": r["recipe"] or "", "starred": bool(r["starred"]), "error": r["error"]}
                     for r in rows],
            "models": {k: v["label"] + ("" if shutil.which(v["edit"]) else " (not installed on this Mac)")
                       for k, v in MODELS.items()}, "default_model": DEFAULT_MODEL}

@admin.post("/api/try", status_code=202, dependencies=changes)
def console_try(preset: str = Form("custom_edit"), prompt: str = Form(""), versions: int = Form(1),
                image: UploadFile | None = File(None), reference: UploadFile | None = File(None),
                model: str = Form(""), face: str = Form(""), user: dict = Depends(need("try.use"))):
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
    face_row = None
    if face:
        with db() as c:
            face_row = c.execute("SELECT * FROM faces WHERE id=? AND owner=?", (face, try_owner(user))).fetchone()
        if face_row is None or not (face_dir(face) / "lora.safetensors").exists():
            raise HTTPException(400, "That face is not trained yet")
    copy = lambda data: SimpleNamespace(file=io.BytesIO(data)) if data is not None else None
    started = []
    for _ in range(versions):
        try:
            started.append(create_job(try_owner(user), preset, prompt, copy(raw), copy(ref), model or None, face_row))
        except HTTPException:
            if not started:
                raise
            break  # the queue filled up part-way: keep the versions already started
    return {"jobs": started}

@admin.get("/api/try/{job_id}/image")
def console_try_image(job_id: str, user: dict = Depends(need("try.use"))):
    return result_file(job_id, try_owner(user))

@admin.post("/api/try/{job_id}/star", dependencies=changes)
def console_try_star(job_id: str, starred: bool = Form(...), user: dict = Depends(need("try.use"))):
    """Star the versions you like; starred ones become favourites you can start from again."""
    get_owned(job_id, try_owner(user))
    with db() as c:
        c.execute("UPDATE jobs SET starred=? WHERE id=?", (int(starred), job_id))
    return {"starred": starred}

@admin.delete("/api/try/{job_id}", status_code=204, dependencies=changes)
def console_try_delete(job_id: str, user: dict = Depends(need("try.use"))):
    delete_job(job_id, try_owner(user))

@admin.get("/api/feedback")
def console_feedback(user: dict = Depends(need("overview.view"))):
    """What people thought of their results, to tune the portrait instruction."""
    since = time.time() - 30 * 86400
    with db() as c:
        totals = c.execute("SELECT owner, preset, COUNT(*) n, SUM(kept) kept FROM feedback WHERE created >= ? "
                           "GROUP BY owner, preset ORDER BY n DESC", (since,)).fetchall()
        recent = c.execute("SELECT * FROM feedback WHERE comment IS NOT NULL ORDER BY created DESC LIMIT 200").fetchall()
    return {"days": 30, "keep_days": FEEDBACK_DAYS,
            "totals": [{"app": r["owner"], "preset": r["preset"], "count": r["n"], "kept": r["kept"] or 0} for r in totals],
            "comments": [{"app": r["owner"], "preset": r["preset"], "kept": bool(r["kept"]), "comment": r["comment"],
                          "at": iso(r["created"])} for r in recent]}

@admin.get("/api/study")
def console_study(user: dict = Depends(need("study.view"))):
    with db() as c:
        rows = c.execute("SELECT * FROM study ORDER BY created DESC LIMIT 200").fetchall()
        total = c.execute("SELECT COUNT(*) n, COUNT(DISTINCT owner || ' ' || subject) people FROM study").fetchone()
    return {"days": STUDY_DAYS, "count": total["n"], "people": total["people"],
            "items": [{"id": r["id"], "app": r["owner"], "subject": r["subject"], "preset": r["preset"], "kept": bool(r["kept"]),
                       "comment": r["comment"], "consent_version": r["consent_version"], "at": iso(r["created"]),
                       "delete_at": iso(r["created"] + STUDY_DAYS * 86400)} for r in rows]}

@admin.get("/api/study/{study_id}/{which}")
def console_study_photo(study_id: str, which: str, user: dict = Depends(need("study.view"))):
    if which not in ("original", "result") or not re.fullmatch(r"[0-9a-f]{32}", study_id):
        raise HTTPException(404, "Not found")
    path = study_dir(study_id) / f"{which}.png"
    if not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, no-store"})

@admin.delete("/api/study", dependencies=changes)
def console_study_delete(request: Request, app_name: str, subject: str, user: dict = Depends(need("study.view"))):
    deleted = delete_study(app_name, subject)
    audit("study.deleted", f"{app_name} {subject[:12]}… ({deleted})", user["username"], request)
    return {"deleted": deleted}

# --- faces: teach the model a person from their own photos ---

def owned_face(face_id, user):
    with db() as c:
        row = c.execute("SELECT * FROM faces WHERE id=? AND owner=?", (face_id, try_owner(user))).fetchone()
    if not row:
        raise HTTPException(404, "Face not found")
    return row

def face_info(row):
    return {"id": row["id"], "name": row["name"], "status": row["status"], "progress": row["progress"],
            "error": row["error"], "created_at": iso(row["created"]), "trained_at": iso(row["trained"]),
            "usable": (face_dir(row["id"]) / "lora.safetensors").exists(), "photos": face_photos(row["id"])}

@admin.get("/api/faces")
def console_faces(user: dict = Depends(need("try.use"))):
    with db() as c:
        rows = c.execute("SELECT * FROM faces WHERE owner=? ORDER BY created", (try_owner(user),)).fetchall()
        waiting = c.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
    return {"faces": [face_info(r) for r in rows], "min_photos": MIN_FACE_PHOTOS, "max_photos": MAX_FACE_PHOTOS,
            "train_steps": TRAIN_STEPS, "jobs_waiting": waiting}

@admin.post("/api/faces", status_code=201, dependencies=changes)
def console_face_create(request: Request, name: str = Form(...), user: dict = Depends(need("try.use"))):
    name = name.strip()
    if not 1 <= len(name) <= 40:
        raise HTTPException(400, "Give the face a name of up to 40 characters")
    face_id = uuid.uuid4().hex
    # A made-up word the model learns to mean this person; it must not be a real word.
    token = "zq" + "".join(secrets.choice("bcdfghjkmnpqrstvwxz") for _ in range(5))
    (face_dir(face_id) / "data").mkdir(mode=0o700, parents=True)
    with db() as c:
        c.execute("INSERT INTO faces (id, owner, name, token, status, created) VALUES (?,?,?,?,?,?)",
                  (face_id, try_owner(user), name, token, "new", time.time()))
    audit("face.created", f"{face_id[:8]} {name}", user["username"], request)
    return face_info(owned_face(face_id, user))

def add_face_photo(face_id, token, source, caption):
    if len(face_photos(face_id)) >= MAX_FACE_PHOTOS:
        raise HTTPException(400, f"A face can have up to {MAX_FACE_PHOTOS} photos")
    stem = uuid.uuid4().hex[:12]
    data = face_dir(face_id) / "data"
    if isinstance(source, Path):
        with Image.open(source) as im:
            im.convert("RGB").save(data / f"{stem}.png", format="PNG")
    else:
        save_upload(source, data / f"{stem}.png")
    (data / f"{stem}.txt").write_text(caption.format(token=token))
    return stem

@admin.post("/api/faces/{face_id}/photos", dependencies=changes)
def console_face_photos(face_id: str, photos: list[UploadFile] = File(...), user: dict = Depends(need("try.use"))):
    face = owned_face(face_id, user)
    if face["status"] in ("queued", "training"):
        raise HTTPException(409, "Wait for training to finish")
    added = 0
    try:
        for photo in photos:
            add_face_photo(face_id, face["token"], photo, "a photo of {token}")
            added += 1
    finally:
        for photo in photos:
            photo.file.close()
    return {"added": added, "photos": face_photos(face_id)}

@admin.post("/api/faces/{face_id}/photos/from-result", dependencies=changes)
def console_face_from_result(face_id: str, job_id: str = Form(...), user: dict = Depends(need("try.use"))):
    """Add one of your results to the face's photos, so the next training learns the look you picked."""
    face = owned_face(face_id, user)
    if face["status"] in ("queued", "training"):
        raise HTTPException(409, "Wait for training to finish")
    job = get_owned(job_id, try_owner(user))
    if job["status"] != "succeeded":
        raise HTTPException(409, "That result is not ready")
    add_face_photo(face_id, face["token"], path_for(job_id) / "output.png",
                   "a studio headshot photo of {token}, plain white background")
    return {"photos": face_photos(face_id)}

@admin.get("/api/faces/{face_id}/photos/{photo}")
def console_face_photo(face_id: str, photo: str, user: dict = Depends(need("try.use"))):
    owned_face(face_id, user)
    if photo not in face_photos(face_id):
        raise HTTPException(404, "Photo not found")
    return FileResponse(face_dir(face_id) / "data" / f"{photo}.png", media_type="image/png",
                        headers={"Cache-Control": "private, no-store"})

@admin.delete("/api/faces/{face_id}/photos/{photo}", status_code=204, dependencies=changes)
def console_face_photo_delete(face_id: str, photo: str, user: dict = Depends(need("try.use"))):
    face = owned_face(face_id, user)
    if face["status"] in ("queued", "training"):
        raise HTTPException(409, "Wait for training to finish")
    if photo not in face_photos(face_id):
        raise HTTPException(404, "Photo not found")
    for ext in ("png", "txt"):
        (face_dir(face_id) / "data" / f"{photo}.{ext}").unlink(missing_ok=True)

@admin.post("/api/faces/{face_id}/train", dependencies=changes)
def console_face_train(face_id: str, request: Request, user: dict = Depends(need("try.use"))):
    face = owned_face(face_id, user)
    if face["status"] in ("queued", "training"):
        raise HTTPException(409, "Already training")
    if len(face_photos(face_id)) < MIN_FACE_PHOTOS:
        raise HTTPException(400, f"Add at least {MIN_FACE_PHOTOS} photos first")
    if not shutil.which("mflux-train"):
        raise HTTPException(503, "mflux-train is not installed on this Mac")
    shutil.rmtree(face_dir(face_id) / "train", ignore_errors=True)  # a new run, not a resume
    (face_dir(face_id) / "train.json").unlink(missing_ok=True)
    with db() as c:
        c.execute("UPDATE faces SET status='queued', progress=0, error=NULL WHERE id=?", (face_id,))
    audit("face.training_started", f"{face_id[:8]} {face['name']}", user["username"], request)
    return face_info(owned_face(face_id, user))

@admin.post("/api/faces/{face_id}/stop", dependencies=changes)
def console_face_stop(face_id: str, user: dict = Depends(need("try.use"))):
    face = owned_face(face_id, user)
    if face["status"] == "training":
        TRAIN_CANCEL.set()
    elif face["status"] == "queued":
        with db() as c:
            c.execute("UPDATE faces SET status='failed', error='Stopped' WHERE id=? AND status='queued'", (face_id,))
        shutil.rmtree(face_dir(face_id) / "train", ignore_errors=True)
        (face_dir(face_id) / "train.json").unlink(missing_ok=True)
    return face_info(owned_face(face_id, user))

@admin.delete("/api/faces/{face_id}", status_code=204, dependencies=changes)
def console_face_delete(face_id: str, request: Request, user: dict = Depends(need("try.use"))):
    face = owned_face(face_id, user)
    if face["status"] == "training":
        raise HTTPException(409, "Stop training first")
    with db() as c:
        c.execute("DELETE FROM faces WHERE id=?", (face_id,))
    shutil.rmtree(face_dir(face_id), ignore_errors=True)
    audit("face.deleted", f"{face_id[:8]} {face['name']}", user["username"], request)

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
    system.restart_soon(before=stop_work)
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
