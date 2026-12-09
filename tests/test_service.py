import io
import json
import zipfile
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import service

KEY_A, KEY_B = "a" * 40, "b" * 40
A = {"Authorization": "Bearer " + KEY_A}
B = {"Authorization": "Bearer " + KEY_B}


def png(size=(128, 128), mode="RGB", color="black"):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("GET_IMAGE_APP_KEYS", json.dumps({"get.ride": KEY_A, "other": KEY_B}))
    monkeypatch.setattr(service, "ROOT", tmp_path)
    calls = []

    def fake_model(cmd, cwd, **kw):
        calls.append(cmd)
        if cmd[0] == "mflux-train":  # writes the last checkpoint of the run, fresh or resumed
            config = json.loads((Path(cwd) / "train.json").read_text())
            out = Path(config["checkpoint"]["output_path"])
            out.mkdir(parents=True, exist_ok=True)
            step = config["checkpoint"]["save_frequency"] * 20
            with zipfile.ZipFile(out / f"{step:07d}_checkpoint.zip", "w") as z:
                z.writestr(f"{step:07d}_adapter.safetensors", b"lora")
            return
        output = Path(cmd[cmd.index("--output") + 1])
        Image.new("RGB", (768, 992), "white").save(output)

    monkeypatch.setattr(service, "run_model", fake_model)
    return tmp_path, calls


@pytest.fixture
def no_worker(monkeypatch):
    """Keep submitted jobs queued by not starting the worker thread."""
    monkeypatch.setattr(service, "worker", lambda: None)


def wait_done(client, path, headers=A):
    for _ in range(100):
        state = client.get(path, headers=headers).json()
        if state["status"] in {"succeeded", "failed"}:
            return state
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_job_lifecycle(env):
    tmp_path, calls = env
    with TestClient(service.app) as client:
        assert client.post("/v1/jobs", data={"preset": "generate", "prompt": "test"}).status_code == 401
        invalid = client.post("/v1/jobs", headers=A, data={"preset": "custom_edit", "prompt": "test"},
                              files={"image": ("bad.png", b"not an image", "image/png")})
        assert invalid.status_code == 400
        created = client.post("/v1/jobs", headers=A, data={"preset": "professional_portrait"},
                              files={"image": ("source.png", png(), "image/png")})
        assert created.status_code == 202
        job = created.json()["id"]
        path = "/v1/jobs/" + job
        assert client.get(path, headers=B).status_code == 404
        assert client.get(path + "/image", headers=B).status_code == 404
        state = wait_done(client, path)
        assert state["status"] == "succeeded"
        assert state["official_id_eligible"] is False
        result = client.get(path + "/image", headers=A)
        assert result.status_code == 200
        assert result.headers["X-AI-Generated"] == "true"
        assert Image.open(io.BytesIO(result.content)).size == (896, 1152)
        assert calls[0][0] == "mflux-generate-flux2-edit"
        assert not (tmp_path / job / "input.png").exists()
        assert client.delete(path, headers=B).status_code == 404
        assert client.delete(path, headers=A).status_code == 204
        assert client.get(path, headers=A).status_code == 404
        assert not (tmp_path / job).exists()


def test_generate_without_image(env):
    _, calls = env
    with TestClient(service.app) as client:
        created = client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "a red bicycle"})
        assert created.status_code == 202
        path = "/v1/jobs/" + created.json()["id"]
        assert wait_done(client, path)["status"] == "succeeded"
        cmd = calls[0]
        assert cmd[0] == "mflux-generate-flux2"
        assert "--image-paths" not in cmd
        assert "--prompt=a red bicycle" in cmd
        assert Image.open(io.BytesIO(client.get(path + "/image", headers=A).content)).size == (768, 992)
        assert cmd[cmd.index("--quantize") + 1] == "8" and cmd[cmd.index("--width") + 1] == "1024"


@pytest.mark.parametrize("data, files", [
    ({"preset": "generate", "prompt": "x"}, {"image": ("s.png", png(), "image/png")}),
    ({"preset": "custom_edit", "prompt": "x"}, None),
    ({"preset": "custom_edit", "prompt": "   "}, {"image": ("s.png", png(), "image/png")}),
    ({"preset": "nope"}, {"image": ("s.png", png(), "image/png")}),
    ({"preset": "generate", "prompt": "x" * 1501}, None),
])
def test_rejects_bad_requests(env, data, files):
    tmp_path, _ = env
    with TestClient(service.app) as client:
        assert client.post("/v1/jobs", headers=A, data=data, files=files).status_code == 400
    assert [p for p in tmp_path.iterdir() if p.is_dir()] == []


def test_rejects_oversized_upload(env):
    tmp_path, _ = env
    with TestClient(service.app) as client:
        big = b"\0" * (service.MAX_BYTES + 1)
        r = client.post("/v1/jobs", headers=A, data={"preset": "white_background"},
                        files={"image": ("big.png", big, "image/png")})
        assert r.status_code == 413
    assert [p for p in tmp_path.iterdir() if p.is_dir()] == []


def test_queue_limit_per_app(env, no_worker, monkeypatch):
    with TestClient(service.app) as client:
        for _ in range(service.MAX_ACTIVE_JOBS):
            assert client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x"}).status_code == 202
        # The early check rejects before the upload is decoded.
        decoded = []
        monkeypatch.setattr(service, "flatten", lambda im: decoded.append(im))
        full = client.post("/v1/jobs", headers=A, data={"preset": "white_background"},
                           files={"image": ("s.png", png(), "image/png")})
        assert full.status_code == 429
        assert decoded == []
        # Another app's queue is independent.
        assert client.post("/v1/jobs", headers=B, data={"preset": "generate", "prompt": "x"}).status_code == 202


def test_delete_queued_job(env, no_worker):
    tmp_path, _ = env
    with TestClient(service.app) as client:
        created = client.post("/v1/jobs", headers=A, data={"preset": "white_background"},
                              files={"image": ("s.png", png(), "image/png")})
        job = created.json()["id"]
        assert (tmp_path / job / "input.png").exists()
        assert client.get("/v1/jobs/" + job + "/image", headers=A).status_code == 409
        assert client.delete("/v1/jobs/" + job, headers=A).status_code == 204
        assert not (tmp_path / job).exists()


def test_failed_job_cleans_up(env, monkeypatch):
    tmp_path, _ = env

    def broken_model(cmd, cwd):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(service, "run_model", broken_model)
    with TestClient(service.app) as client:
        created = client.post("/v1/jobs", headers=A, data={"preset": "white_background"},
                              files={"image": ("s.png", png(), "image/png")})
        path = "/v1/jobs/" + created.json()["id"]
        state = wait_done(client, path)
        assert state["status"] == "failed"
        assert state["result"] is None
        assert client.get(path + "/image", headers=A).status_code == 409
        assert not (tmp_path / created.json()["id"]).exists()
        assert client.delete(path, headers=A).status_code == 204


def test_restart_fails_interrupted_jobs_and_removes_files(env, no_worker):
    tmp_path, _ = env
    with TestClient(service.app) as client:
        created = client.post("/v1/jobs", headers=A, data={"preset": "white_background"},
                              files={"image": ("s.png", png(), "image/png")})
        job = created.json()["id"]
    # Simulate a crash while the job was running.
    conn = sqlite3.connect(tmp_path / "jobs.sqlite")
    with conn:
        conn.execute("UPDATE jobs SET status='running' WHERE id=?", (job,))
    conn.close()
    assert (tmp_path / job / "input.png").exists()
    with TestClient(service.app) as client:
        state = client.get("/v1/jobs/" + job, headers=A).json()
        assert state["status"] == "failed"
    assert not (tmp_path / job).exists()


def test_transparent_upload_flattened_to_white(env, no_worker):
    tmp_path, _ = env
    with TestClient(service.app) as client:
        source = png(mode="RGBA", color=(0, 0, 0, 0))
        created = client.post("/v1/jobs", headers=A, data={"preset": "white_background"},
                              files={"image": ("t.png", source, "image/png")})
        job = created.json()["id"]
    with Image.open(tmp_path / job / "input.png") as im:
        assert im.mode == "RGB"
        assert im.getpixel((0, 0)) == (255, 255, 255)


def test_run_model_stops_on_shutdown(tmp_path):
    service.STOP.clear()
    start = time.monotonic()
    threading.Timer(0.3, service.STOP.set).start()
    try:
        with pytest.raises(RuntimeError, match="interrupted"):
            service.run_model(["sleep", "30"], tmp_path)
    finally:
        service.STOP.clear()
    assert time.monotonic() - start < 5
    assert service.CURRENT is None


def test_run_model_reports_failure(tmp_path):
    service.STOP.clear()
    with pytest.raises(Exception):
        service.run_model(["false"], tmp_path)


# --- Console at /admin: Cloudflare Access in front, then username and password ---

from cryptography.hazmat.primitives.asymmetric import rsa
import jwt as pyjwt

TEAM, AUD = "team.cloudflareaccess.com", "aud-tag-123"
SIGNING_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
CHANGE = {"X-Requested-With": "get-image"}


class FakeJwks:
    def get_signing_key_from_jwt(self, token):
        class K:
            key = SIGNING_KEY.public_key()
        return K()


def access_token(aud=AUD, iss=f"https://{TEAM}", exp=3600, key=SIGNING_KEY):
    now = int(time.time())
    return pyjwt.encode({"email": "owner@example.com", "aud": [aud], "iss": iss, "iat": now, "exp": now + exp},
                        key, algorithm="RS256")


def add_user(name, role, password="correct horse battery"):
    service.setup_storage()
    with service.db() as c:
        c.execute("INSERT INTO admin_users VALUES (?,?,?,?,NULL)", (name, service.hash_password(password), role, time.time()))


def console_client(access=True):
    """A browser: HTTPS (the session cookie is Secure) and, when asked, the header Access adds."""
    client = TestClient(service.app, base_url="https://image.test")
    if access:
        client.headers["Cf-Access-Jwt-Assertion"] = access_token()
    return client


def login(client, name, password="correct horse battery", remember=False):
    return client.post("/admin/session/login", headers=CHANGE,
                       data={"username": name, "password": password, "remember": str(remember).lower()})


@pytest.fixture
def console(env, monkeypatch):
    monkeypatch.setenv("GET_IMAGE_ACCESS_TEAM", TEAM)
    monkeypatch.setenv("GET_IMAGE_ACCESS_AUD", AUD)
    monkeypatch.setattr(service, "access_jwks", lambda team: FakeJwks())
    monkeypatch.setattr(service, "FAILED_LOGINS", {})
    add_user("kabeer", "owner")
    return env


def test_access_token_checked_before_anything(console):
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with console_client(access=False) as client:
        assert client.get("/admin").status_code == 403
        assert login(client, "kabeer").status_code == 403
        for bad in (access_token(aud="other-app"), access_token(iss="https://evil.example"),
                    access_token(exp=-60), access_token(key=other_key), "not-a-token"):
            assert client.get("/admin", headers={"Cf-Access-Jwt-Assertion": bad}).status_code == 403
        # The app API is not behind Access.
        assert client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x"}).status_code == 202


def test_sign_in_and_out(console):
    with console_client() as client:
        page = client.get("/admin")
        assert page.status_code == 200 and "get<span>.image</span>" in page.text
        assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
        assert client.get("/admin/session/me").status_code == 401
        assert client.get("/admin/api/overview").status_code == 401
        assert login(client, "kabeer", "wrong password!").status_code == 401
        assert login(client, "nobody").status_code == 401
        # Sign-in needs the console's own header, so other sites cannot post it.
        assert client.post("/admin/session/login", data={"username": "kabeer", "password": "correct horse battery"}).status_code == 403
        r = login(client, "kabeer")
        assert r.status_code == 200 and r.json()["role"] == "owner"
        cookie = r.headers["set-cookie"].lower()
        assert "httponly" in cookie and "secure" in cookie and "samesite=strict" in cookie and "path=/admin" in cookie
        assert "max-age" not in cookie
        me = client.get("/admin/session/me").json()
        assert me["username"] == "kabeer" and "users.manage" in me["perms"]
        assert "max-age=2592000" in login(client, "kabeer", remember=True).headers["set-cookie"].lower()
        assert client.post("/admin/session/logout", headers=CHANGE).status_code == 200
        assert client.get("/admin/session/me").status_code == 401


def test_forged_or_expired_session_rejected(console):
    with console_client() as client:
        value, _ = service.make_session("kabeer", False)
        name, exp, sig = value.split("|")
        for bad in (f"kabeer|{int(exp) + 999}|{sig}", f"admin|{exp}|{sig}", "kabeer|1|" + sig, "garbage"):
            client.cookies.set(service.SESSION_COOKIE, bad, domain="image.test", path="/admin")
            assert client.get("/admin/session/me").status_code == 401
        client.cookies.set(service.SESSION_COOKIE, value, domain="image.test", path="/admin")
        assert client.get("/admin/session/me").status_code == 200


def test_too_many_wrong_passwords(console):
    with console_client() as client:
        for _ in range(10):
            assert login(client, "kabeer", "wrong password!").status_code == 401
        assert login(client, "kabeer").status_code == 429


def test_users_roles_and_permissions(console):
    with console_client() as owner, console_client() as op, console_client() as aud:
        login(owner, "kabeer")
        mk = lambda **d: owner.post("/admin/api/users", headers=CHANGE, data=d)
        assert mk(username="x", password="correct horse battery", role="operator").status_code == 400
        assert mk(username="ops", password="five5", role="operator").status_code == 400
        assert mk(username="six", password="six666", role="auditor").status_code == 201
        assert mk(username="ops", password="correct horse battery", role="king").status_code == 400
        assert mk(username="ops", password="correct horse battery", role="operator").status_code == 201
        assert mk(username="ops", password="correct horse battery", role="operator").status_code == 409
        assert mk(username="audit", password="correct horse battery", role="auditor").status_code == 201
        users = owner.get("/admin/api/users").json()
        assert [u["username"] for u in users["users"]] == ["kabeer", "six", "ops", "audit"]
        assert set(users["roles"]) == {"owner", "admin", "operator", "auditor"}
        assert "password_hash" not in str(users)

        login(op, "ops"); login(aud, "audit")
        # Operator: Try it and jobs, no API keys, no users, no audit, no updates.
        assert op.post("/admin/api/try", headers=CHANGE, data={"preset": "generate", "prompt": "x"}).status_code == 202
        assert op.get("/admin/api/jobs").status_code == 200
        assert op.post("/admin/api/clients", headers=CHANGE, data={"name": "nope"}).status_code == 403
        assert op.get("/admin/api/users").status_code == 403
        assert op.get("/admin/api/audit").status_code == 403
        assert op.get("/admin/api/system").status_code == 403
        # Auditor: read only.
        assert aud.get("/admin/api/audit").status_code == 200
        assert aud.post("/admin/api/try", headers=CHANGE, data={"preset": "generate", "prompt": "x"}).status_code == 403
        # Role changes and deletions apply at once.
        assert owner.patch("/admin/api/users/ops", headers=CHANGE, data={"role": "admin"}).status_code == 200
        assert op.post("/admin/api/clients", headers=CHANGE, data={"name": "by.ops"}).status_code == 201
        assert op.get("/admin/api/users").status_code == 403
        assert owner.delete("/admin/api/users/ops", headers=CHANGE).status_code == 204
        assert op.get("/admin/session/me").status_code == 401
        # Keep at least one owner; you cannot delete yourself.
        assert owner.delete("/admin/api/users/kabeer", headers=CHANGE).status_code == 400
        assert owner.patch("/admin/api/users/kabeer", headers=CHANGE, data={"role": "admin"}).status_code == 400
        # Password reset by the owner, then the user changes it themselves.
        assert owner.patch("/admin/api/users/audit", headers=CHANGE, data={"password": "brand new password"}).status_code == 200
        assert login(aud, "audit").status_code == 401
        assert login(aud, "audit", "brand new password").status_code == 200
        assert aud.post("/admin/api/account/password", headers=CHANGE, data={"current": "wrong", "new": "another password!"}).status_code == 400
        assert aud.post("/admin/api/account/password", headers=CHANGE, data={"current": "brand new password", "new": "another password!"}).status_code == 200
        assert login(aud, "audit", "another password!").status_code == 200
        actions = [e["action"] for e in owner.get("/admin/api/audit").json()["events"]]
        for a in ("user.created", "user.changed", "user.deleted", "user.password_changed", "client.created", "user.signed_in"):
            assert a in actions


def test_console_apps_create_use_revoke(console):
    with console_client() as client:
        login(client, "kabeer")
        assert client.post("/admin/api/clients", data={"name": "get.apad"}).status_code == 403
        assert client.post("/admin/api/clients", headers=CHANGE, data={"name": "Bad Name!"}).status_code == 400
        assert client.post("/admin/api/clients", headers=CHANGE, data={"name": "get.ride"}).status_code == 400
        made = client.post("/admin/api/clients", headers=CHANGE, data={"name": "get.apad"})
        assert made.status_code == 201
        key, cid = made.json()["api_key"], made.json()["id"]
        assert client.post("/admin/api/clients", headers=CHANGE, data={"name": "get.apad"}).status_code == 409
        auth = {"Authorization": "Bearer " + key}
        job = client.post("/v1/jobs", headers=auth, data={"preset": "generate", "prompt": "secret prompt"})
        assert job.status_code == 202
        assert wait_done(client, "/v1/jobs/" + job.json()["id"], auth)["status"] == "succeeded"
        overview = client.get("/admin/api/overview").json()
        apad = next(c for c in overview["clients"] if c["name"] == "get.apad")
        assert apad["jobs"] == 1 and apad["key_prefix"] == key[:9] and "api_key" not in apad
        assert any(c["name"] == "get.ride" and c["from_config"] for c in overview["clients"])
        assert overview["stats"]["succeeded"] == 1
        jobs = client.get("/admin/api/jobs")
        assert jobs.json()["jobs"][0]["client"] == "get.apad" and "secret prompt" not in jobs.text
        assert client.delete("/admin/api/clients/" + cid, headers=CHANGE).status_code == 204
        assert client.get("/v1/jobs/" + job.json()["id"], headers=auth).status_code == 401


def test_try_it_is_private_per_user(console):
    add_user("ops", "operator")
    with console_client() as me, console_client() as other:
        login(me, "kabeer"); login(other, "ops")
        made = me.post("/admin/api/try", headers=CHANGE, data={"preset": "white_background"},
                       files={"image": ("s.png", png(), "image/png")})
        assert made.status_code == 202
        job = made.json()["jobs"][0]["id"]
        for _ in range(100):
            mine = me.get("/admin/api/try").json()["jobs"]
            if mine[0]["status"] == "succeeded":
                break
            time.sleep(0.05)
        assert me.get(mine[0]["result"]).headers["content-type"] == "image/png"
        assert other.get("/admin/api/try").json()["jobs"] == []
        assert other.get(mine[0]["result"]).status_code == 404
        assert me.get("/v1/jobs/" + job, headers=A).status_code == 404
        assert me.get("/admin/api/jobs").json()["jobs"][0]["client"] == "console"
        assert me.get("/admin/api/overview").json()["stats"]["jobs"] == 0
        assert me.delete("/admin/api/try/" + job).status_code == 403
        assert me.delete("/admin/api/try/" + job, headers=CHANGE).status_code == 204


def test_changelog_and_update_permissions(console, monkeypatch):
    add_user("adm", "admin")
    monkeypatch.setattr(service.system, "check", lambda: {"updatable": False, "waiting": [], "reason": "Up to date."})
    with console_client() as owner, console_client() as adm:
        login(owner, "kabeer"); login(adm, "adm")
        assert "entries" in adm.get("/admin/api/changelog").json()
        assert adm.get("/admin/api/system").status_code == 403
        assert adm.post("/admin/api/system/update", headers=CHANGE).status_code == 403
        assert owner.get("/admin/api/system").json()["reason"] == "Up to date."

        def fail():
            raise service.system.UpdateError("already up to date")
        monkeypatch.setattr(service.system, "update", fail)
        r = owner.post("/admin/api/system/update", headers=CHANGE)
        assert r.status_code == 409 and "up to date" in r.json()["detail"]
        assert owner.get("/admin/api/changelog").json()["entries"][0]["status"] == "failed"


def test_deleting_queued_job_marks_usage_cancelled(console, no_worker):
    with console_client() as client:
        login(client, "kabeer")
        job = client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x"}).json()["id"]
        assert client.delete("/v1/jobs/" + job, headers=A).status_code == 204
        assert client.get("/admin/api/jobs").json()["jobs"][0]["status"] == "cancelled"


def test_add_user_command(env, monkeypatch, capsys):
    answers = iter(["correct horse battery", "correct horse battery"])
    monkeypatch.setattr("getpass.getpass", lambda prompt="": next(answers))
    service.add_user_command(["Kabeer"])
    assert "Created kabeer (owner)" in capsys.readouterr().out
    with service.db() as c:
        row = c.execute("SELECT role, password_hash FROM admin_users WHERE username='kabeer'").fetchone()
    assert row["role"] == "owner" and service.check_password("correct horse battery", row["password_hash"])


def test_try_it_makes_several_versions(console):
    with console_client() as client:
        login(client, "kabeer")
        assert client.post("/admin/api/try", headers=CHANGE, data={"preset": "generate", "prompt": "x", "versions": "5"}).status_code == 400
        r = client.post("/admin/api/try", headers=CHANGE, data={"preset": "white_background", "versions": "4"},
                        files={"image": ("s.png", png(), "image/png")})
        assert r.status_code == 202 and len(r.json()["jobs"]) == 4
        for _ in range(200):
            jobs = client.get("/admin/api/try").json()["jobs"]
            if all(j["status"] == "succeeded" for j in jobs):
                break
            time.sleep(0.05)
        assert len(jobs) == 4 and all(j["status"] == "succeeded" for j in jobs)
        _, calls = console
        seeds = {c[c.index("--seed") + 1] for c in calls}
        assert len(seeds) == 4


def test_versions_stop_when_queue_is_full(console, no_worker):
    with console_client() as client:
        login(client, "kabeer")
        for _ in range(8):
            client.post("/admin/api/try", headers=CHANGE, data={"preset": "generate", "prompt": "x"})
        r = client.post("/admin/api/try", headers=CHANGE, data={"preset": "generate", "prompt": "x", "versions": "4"})
        assert r.status_code == 202 and len(r.json()["jobs"]) == 2
        assert client.post("/admin/api/try", headers=CHANGE, data={"preset": "generate", "prompt": "x"}).status_code == 429


def test_try_it_reference_image(console):
    with console_client() as client:
        login(client, "kabeer")
        ref = {"image": ("a.png", png(), "image/png"), "reference": ("b.png", png(color="white"), "image/png")}
        bad = client.post("/admin/api/try", headers=CHANGE, data={"preset": "white_background"}, files=ref)
        assert bad.status_code == 400
        r = client.post("/admin/api/try", headers=CHANGE, data={"preset": "custom_edit", "prompt": "use the beard from image 2"},
                        files={"image": ("a.png", png(), "image/png"), "reference": ("b.png", png(color="white"), "image/png")})
        assert r.status_code == 202
        for _ in range(200):
            jobs = client.get("/admin/api/try").json()["jobs"]
            if jobs[0]["status"] == "succeeded":
                break
            time.sleep(0.05)
        assert jobs[0]["status"] == "succeeded"
        _, calls = console
        cmd = calls[-1]
        paths = cmd[cmd.index("--image-paths") + 1:]
        assert [p.rsplit("/", 1)[-1] for p in paths] == ["input.png", "ref.png"]
        job_dir = service.path_for(jobs[0]["id"])
        assert not (job_dir / "ref.png").exists() and not (job_dir / "input.png").exists()


def wait_try(client, count=None):
    for _ in range(200):
        jobs = client.get("/admin/api/try").json()["jobs"]
        if jobs and all(j["status"] in ("succeeded", "failed") for j in jobs):
            return jobs
        time.sleep(0.05)
    raise AssertionError("jobs did not finish")


def test_try_it_model_choice_and_stars(console):
    with console_client() as client:
        login(client, "kabeer")
        assert client.post("/admin/api/try", headers=CHANGE, data={"preset": "generate", "prompt": "x", "model": "nope"}).status_code == 400
        assert client.post("/admin/api/try", headers=CHANGE, data={"preset": "generate", "prompt": "x", "model": "flux3-image-klein"}).status_code == 400
        r = client.post("/admin/api/try", headers=CHANGE, data={"preset": "professional_portrait", "model": "flux2-klein-4b"},
                        files={"image": ("a.png", png(), "image/png")})
        assert r.status_code == 202
        jobs = wait_try(client)
        _, calls = console
        cmd = calls[-1]
        assert cmd[0] == "mflux-generate-flux2-edit" and cmd[cmd.index("--model") + 1] == "flux2-klein-4b"
        assert list(client.get("/admin/api/try").json()["models"]) == ["flux2-klein-4b"]
        assert jobs[0]["model"] == "flux2-klein-4b" and jobs[0]["starred"] is False
        client.post("/admin/api/try", headers=CHANGE, data={"preset": "generate", "prompt": "a red bicycle"})
        jobs = wait_try(client)
        mine = next(j for j in jobs if j["preset"] == "generate")
        assert mine["prompt"] == "a red bicycle"  # kept so a favourite can be reused
        assert client.post(f"/admin/api/try/{mine['id']}/star", headers=CHANGE, data={"starred": "true"}).status_code == 200
        assert next(j for j in client.get("/admin/api/try").json()["jobs"] if j["id"] == mine["id"])["starred"] is True


def test_face_training_and_use(console, monkeypatch):
    monkeypatch.setattr(service.shutil, "which", lambda name: "/usr/bin/" + name)
    with console_client() as client:
        login(client, "kabeer")
        face = client.post("/admin/api/faces", headers=CHANGE, data={"name": "Me"}).json()
        fid = face["id"]
        assert client.post(f"/admin/api/faces/{fid}/train", headers=CHANGE).status_code == 400  # no photos yet
        files = [("photos", (f"{i}.png", png(), "image/png")) for i in range(10)]
        r = client.post(f"/admin/api/faces/{fid}/photos", headers=CHANGE, files=files)
        assert r.status_code == 200 and len(r.json()["photos"]) == 10
        photo = r.json()["photos"][0]
        assert client.get(f"/admin/api/faces/{fid}/photos/{photo}").status_code == 200
        caption = (service.face_dir(fid) / "data" / f"{photo}.txt").read_text()
        assert caption.startswith("a photo of zq")
        # Not trained yet, so it cannot be used.
        assert client.post("/admin/api/try", headers=CHANGE, data={"preset": "face_portrait", "face": fid}).status_code == 400
        assert client.post(f"/admin/api/faces/{fid}/train", headers=CHANGE).status_code == 200
        for _ in range(200):
            face = next(f for f in client.get("/admin/api/faces").json()["faces"] if f["id"] == fid)
            if face["status"] in ("ready", "failed"):
                break
            time.sleep(0.05)
        assert face["status"] == "ready" and face["usable"], face
        _, calls = console
        config = service.training_config(fid, 10)[1]
        # 10 photos: twenty checkpoints, the last one at the final step
        assert config["model"] == "flux2-klein-base-4b"
        assert config["checkpoint"]["save_frequency"] * 20 == config["training_loop"]["num_epochs"] * 10
        assert not (service.face_dir(fid) / "train").exists()
        # A portrait from the trained face alone, no photo needed.
        r = client.post("/admin/api/try", headers=CHANGE, data={"preset": "face_portrait", "face": fid})
        assert r.status_code == 202, r.text
        jobs = wait_try(client)
        assert jobs[0]["status"] == "succeeded" and jobs[0]["face_name"] == "Me"
        cmd = calls[-1]
        assert cmd[0] == "mflux-generate-flux2" and cmd[cmd.index("--lora") + 1].endswith("lora.safetensors")
        token = caption.removeprefix("a photo of ")
        assert token in next(a for a in cmd if a.startswith("--prompt="))
        # A result can be added to the photos for the next training.
        r = client.post(f"/admin/api/faces/{fid}/photos/from-result", headers=CHANGE, data={"job_id": jobs[0]["id"]})
        assert r.status_code == 200 and len(r.json()["photos"]) == 11
        assert client.delete(f"/admin/api/faces/{fid}", headers=CHANGE).status_code == 204
        assert not service.face_dir(fid).exists()


def test_failure_reason_is_shown(console, monkeypatch):
    def gated(cmd, cwd, **kw):
        Path(kw["log"]).write_text("huggingface_hub.errors.GatedRepoError: 401 Client Error. Access to model is restricted.\n")
        raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(service, "run_model", gated)
    with console_client() as client:
        login(client, "kabeer")
        client.post("/admin/api/try", headers=CHANGE, data={"preset": "professional_portrait"},
                    files={"image": ("a.png", png(), "image/png")})
        job = wait_try(client)[0]
        assert job["status"] == "failed" and "Hugging Face" in job["error"]
        assert not service.path_for(job["id"]).exists()


def test_callback_when_job_finishes(env, monkeypatch):
    import hashlib
    import hmac
    sent = []
    monkeypatch.setattr(service, "post_callback", lambda url, body, headers: sent.append((url, body, headers)) or True)
    url = "https://abc.supabase.co/functions/v1/image-done?t=1"
    with TestClient(service.app) as client:
        for bad in ("http://abc.supabase.co/x", "https://evil.example/x", "https://192.168.1.2/x", "https://abc.supabase.co:8443/x"):
            assert client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x", "callback_url": bad}).status_code == 400
        job = client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x", "callback_url": url}).json()
        wait_done(client, f"/v1/jobs/{job['id']}")
        for _ in range(100):
            if sent:
                break
            time.sleep(0.05)
    assert len(sent) == 1
    got_url, body, headers = sent[0]
    payload = json.loads(body)
    assert got_url == url and payload["event"] == "job.finished" and payload["id"] == job["id"]
    assert payload["status"] == "succeeded" and payload["result"] == f"/v1/jobs/{job['id']}/image"
    secret = hashlib.sha256(KEY_A.encode()).hexdigest()  # the receiver only needs its own app key
    expected = hmac.new(secret.encode(), headers["X-GetImage-Timestamp"].encode() + b"." + body, hashlib.sha256).hexdigest()
    assert headers["X-GetImage-Signature"] == "sha256=" + expected
    for _ in range(100):  # the URL is not kept after delivery
        with service.db() as c:
            kept = c.execute("SELECT callback FROM jobs WHERE id=?", (job["id"],)).fetchone()[0]
        if kept is None:
            break
        time.sleep(0.05)
    assert kept is None


def test_training_resumes_after_a_restart(console, monkeypatch):
    with console_client() as client:
        login(client, "kabeer")
        fid = client.post("/admin/api/faces", headers=CHANGE, data={"name": "Me"}).json()["id"]
    # A run cut off half way: get.image stopped while it trained, leaving its config and a checkpoint.
    total, config = service.training_config(fid, 10)
    (service.face_dir(fid) / "train.json").write_text(json.dumps(config))
    half = service.face_dir(fid) / "train" / f"{total // 2:07d}_checkpoint.zip"
    half.parent.mkdir()
    with zipfile.ZipFile(half, "w") as z:
        z.writestr("x", b"")
    with service.db() as c:
        c.execute("UPDATE faces SET status='training', progress=0.5 WHERE id=?", (fid,))
    with console_client() as client:  # starting again re-queues it and resumes
        login(client, "kabeer")
        for _ in range(200):
            face = client.get("/admin/api/faces").json()["faces"][0]
            if face["status"] == "ready":
                break
            time.sleep(0.05)
        assert face["status"] == "ready" and face["usable"]
    _, calls = console
    assert calls[-1][:2] == ["mflux-train", "--resume"] and calls[-1][2] == str(half)
    assert not (service.face_dir(fid) / "train").exists() and not (service.face_dir(fid) / "train.json").exists()


def test_stopping_mid_training_keeps_checkpoints(console, monkeypatch):
    started = threading.Event()
    def slow_train(cmd, cwd, **kw):
        config = json.loads((Path(cwd) / "train.json").read_text())
        out = Path(config["checkpoint"]["output_path"])
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{config['checkpoint']['save_frequency']:07d}_checkpoint.zip").write_bytes(b"")
        started.set()
        service.STOP.wait(10)  # like a model run killed by a shutdown
        raise RuntimeError("Model run interrupted")
    monkeypatch.setattr(service, "run_model", slow_train)
    monkeypatch.setattr(service.shutil, "which", lambda name: "/usr/bin/" + name)
    with console_client() as client:
        login(client, "kabeer")
        fid = client.post("/admin/api/faces", headers=CHANGE, data={"name": "Me"}).json()["id"]
        client.post(f"/admin/api/faces/{fid}/photos", headers=CHANGE,
                    files=[("photos", (f"{i}.png", png(), "image/png")) for i in range(10)])
        assert client.post(f"/admin/api/faces/{fid}/train", headers=CHANGE).status_code == 200
        assert started.wait(10)
        service.stop_work()  # what an update does before it restarts
    assert service.latest_checkpoint(fid) is not None and (service.face_dir(fid) / "train.json").exists()
    with service.db() as c:
        assert c.execute("SELECT status FROM faces WHERE id=?", (fid,)).fetchone()[0] == "training"


def test_portrait_redo_with_reference_and_comment(env):
    _, calls = env
    with TestClient(service.app) as client:
        files = {"image": ("a.png", png(), "image/png"), "reference": ("b.png", png(color="white"), "image/png")}
        assert client.post("/v1/jobs", headers=A, data={"preset": "professional_portrait", "comment": "x" * 201},
                           files=files).status_code == 400
        assert client.post("/v1/jobs", headers=A, data={"preset": "white_background", "comment": "lighter"},
                           files={"image": ("a.png", png(), "image/png")}).status_code == 400
        r = client.post("/v1/jobs", headers=A, data={"preset": "professional_portrait", "comment": "lighter shirt\nplease"},
                        files=files)
        assert r.status_code == 202, r.text
        wait_done(client, f"/v1/jobs/{r.json()['id']}")
    cmd = calls[-1]
    prompt = next(a for a in cmd if a.startswith("--prompt="))
    assert service.PRESETS["professional_portrait"] in prompt and "image 2" not in prompt.lower()
    assert '"lighter shirt please"' in prompt and prompt.endswith("Do not change any facial features.")
    # The earlier portrait is not given to the model: it would copy that face instead of the real one.
    paths = cmd[cmd.index("--image-paths") + 1:]
    assert [p.rsplit("/", 1)[-1] for p in paths] == ["studio_in.png"]  # the first pass, not ref.png


def test_feedback_after_the_job_is_deleted(console):
    with console_client() as client:
        job = client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x"}).json()
        wait_done(client, f"/v1/jobs/{job['id']}")
        assert client.delete(f"/v1/jobs/{job['id']}", headers=A).status_code == 204
        assert client.post(f"/v1/jobs/{job['id']}/feedback", headers=B, data={"kept": "true"}).status_code == 404
        assert client.post("/v1/jobs/nope/feedback", headers=A, data={"kept": "true"}).status_code == 404
        r = client.post(f"/v1/jobs/{job['id']}/feedback", headers=A, data={"kept": "false", "comment": "too dark"})
        assert r.status_code == 200
        r = client.post(f"/v1/jobs/{job['id']}/feedback", headers=A, data={"kept": "true", "comment": "fine now"})
        login(client, "kabeer")
        fb = client.get("/admin/api/feedback").json()
        assert fb["totals"] == [{"app": "get.ride", "preset": "generate", "count": 1, "kept": 1}]
        assert [c["comment"] for c in fb["comments"]] == ["fine now"]


def test_image_jobs_pause_training(console, monkeypatch):
    runs = []
    def model(cmd, cwd, **kw):
        if cmd[0] != "mflux-train":
            runs.append("image")
            Image.new("RGB", (768, 992), "white").save(Path(cmd[cmd.index("--output") + 1]))
            return
        config = json.loads((Path(cwd) / "train.json").read_text())
        out = Path(config["checkpoint"]["output_path"])
        out.mkdir(parents=True, exist_ok=True)
        freq = config["checkpoint"]["save_frequency"]
        if not runs:  # first run: a checkpoint, then wait until something stops it
            runs.append("train")
            (out / f"{freq:07d}_checkpoint.zip").write_bytes(b"")
            for _ in range(400):
                if kw["cancel"]():
                    raise RuntimeError("Model run interrupted")
                time.sleep(0.05)
            raise AssertionError("training was not paused")
        runs.append("resume" if cmd[1] == "--resume" else "fresh")
        with zipfile.ZipFile(out / f"{freq * 20:07d}_checkpoint.zip", "w") as z:
            z.writestr(f"{freq * 20:07d}_adapter.safetensors", b"lora")
    monkeypatch.setattr(service, "run_model", model)
    monkeypatch.setattr(service.shutil, "which", lambda name: "/usr/bin/" + name)
    with console_client() as client:
        login(client, "kabeer")
        fid = client.post("/admin/api/faces", headers=CHANGE, data={"name": "Me"}).json()["id"]
        client.post(f"/admin/api/faces/{fid}/photos", headers=CHANGE,
                    files=[("photos", (f"{i}.png", png(), "image/png")) for i in range(10)])
        client.post(f"/admin/api/faces/{fid}/train", headers=CHANGE)
        for _ in range(100):
            if runs:
                break
            time.sleep(0.05)
        job = client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x"}).json()
        wait_done(client, f"/v1/jobs/{job['id']}")
        for _ in range(200):
            face = client.get("/admin/api/faces").json()["faces"][0]
            if face["status"] == "ready":
                break
            time.sleep(0.05)
    assert runs == ["train", "image", "resume"] and face["status"] == "ready"


def test_study_photos_need_consent_and_can_be_deleted(console):
    subject = "s" * 40
    def send(client, job_id, **fields):
        data = {"job_id": job_id, "subject": subject, "consent": "true", "kept": "false", "comment": "too dark", **fields}
        files = {"original": ("o.png", png(), "image/png"), "result": ("r.png", png(color="white"), "image/png")}
        return client.post("/v1/study", headers=A, data=data, files=files)
    with console_client() as client:
        job = client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x"}).json()
        wait_done(client, f"/v1/jobs/{job['id']}")
        assert send(client, job["id"], consent="").status_code == 400
        assert send(client, job["id"], consent="false").status_code == 400
        assert send(client, job["id"], subject="60123456789").status_code == 400  # not an opaque id
        assert send(client, "nope").status_code == 404
        assert client.post("/v1/study", headers=B, data={"job_id": job["id"], "subject": subject, "consent": "true", "kept": "true"},
                           files={"original": ("o.png", png(), "image/png"), "result": ("r.png", png(), "image/png")}).status_code == 404
        r = send(client, job["id"], consent_version="2026-12")
        assert r.status_code == 201 and r.json()["delete_after_days"] == 90
        sid = r.json()["id"]
        assert (service.study_dir(sid) / "original.png").exists() and (service.study_dir(sid) / "result.png").exists()
        # Only owners see study photos in the console.
        add_user("ops", "admin")
        login(client, "ops")
        assert client.get("/admin/api/study").status_code == 403
        login(client, "kabeer")
        items = client.get("/admin/api/study").json()["items"]
        assert [i["id"] for i in items] == [sid] and items[0]["comment"] == "too dark" and items[0]["consent_version"] == "2026-12"
        assert client.get(f"/admin/api/study/{sid}/original").status_code == 200
        # Another app cannot delete get.ride's entries; get.ride can.
        assert client.request("DELETE", f"/v1/study?subject={subject}", headers=B).json() == {"deleted": 0}
        assert client.request("DELETE", f"/v1/study?subject={subject}", headers=A).json() == {"deleted": 1}
        assert not service.study_dir(sid).exists()
        # Entries older than 90 days are purged.
        sid = send(client, job["id"]).json()["id"]
        with service.db() as c:
            c.execute("UPDATE study SET created=?", (time.time() - 91 * 86400,))
        service.purge_study()
        assert not service.study_dir(sid).exists() and client.get("/admin/api/study").json()["count"] == 0


def test_passport_frame(monkeypatch):
    blank = Image.new("RGB", (600, 800), "grey")
    assert service.passport_frame(blank) is None  # no face: the photo is used as it is
    # A face near the top-left corner: the crop is 7:9 at the portrait size, and white fills what lies outside.
    monkeypatch.setattr(service, "find_face", lambda rgb: (60.0, 50.0, 100.0, 0.0))
    out = service.passport_frame(blank)
    assert out.size == service.PORTRAIT_SIZE
    assert out.getpixel((2, 2)) == (255, 255, 255) and out.getpixel((out.width // 2, out.height - 5)) == (128, 128, 128)
    assert service.FACE_MODEL.exists()
    # A tilted head: the photo is turned about the eyes so they come out level.
    half = Image.new("RGB", (800, 800), "black")
    half.paste((200, 200, 200), (0, 400, 800, 800))  # the lower half light: its edge runs through the eyes
    tilted = half.rotate(-15, center=(400, 400), fillcolor="black")  # the edge now slopes 15 degrees down to the right
    monkeypatch.setattr(service, "find_face", lambda rgb: (400.0, 400.0, 200.0, 15.0))
    out = service.passport_frame(tilted)
    row = round(out.height * 0.45) + 20  # just below the eyes
    assert out.getpixel((40, row)) == out.getpixel((out.width - 40, row))  # level again: the same on both sides
    monkeypatch.setattr(service, "find_face", lambda rgb: (400.0, 400.0, 200.0, 0.0))
    out = service.passport_frame(tilted)
    assert out.getpixel((40, row)) != out.getpixel((out.width - 40, row))  # left tilted when the tilt is not found


def test_portrait_input_is_framed(env, monkeypatch):
    seen = []
    monkeypatch.setattr(service, "passport_frame", lambda im: seen.append(im.size) or Image.new("RGB", service.PORTRAIT_SIZE, "white"))
    with TestClient(service.app) as client:
        job = client.post("/v1/jobs", headers=A, data={"preset": "professional_portrait"},
                          files={"image": ("a.png", png((300, 500)), "image/png")}).json()
        assert wait_done(client, f"/v1/jobs/{job['id']}")["status"] == "succeeded"
    assert seen[0] == (300, 500)  # the photo, before the model (the ID look frames the result again too)


def test_keep_face_puts_the_real_features_back(monkeypatch):
    before, after = Image.new("RGB", (400, 500), (170, 130, 110)), Image.new("RGB", (400, 500), (190, 150, 130))
    before.paste((20, 20, 20), (195, 235, 206, 246))  # a real feature (say a mole) the model left out
    monkeypatch.setattr(service, "face_points", lambda rgb: None)
    assert service.keep_face(before, after) is after  # no face found: the model's result as it is
    pts = __import__("numpy").array([[160, 200], [240, 200], [200, 240], [170, 290], [230, 290]], dtype="float32")
    monkeypatch.setattr(service, "face_points", lambda rgb: pts)
    out = service.keep_face(before, after)
    assert sum(out.getpixel((200, 240))) < 250  # the real feature is back
    assert all(abs(x - y) <= 6 for x, y in zip(out.getpixel((200, 280)), (190, 150, 130)))  # in the model's light
    assert out.getpixel((10, 10)) == (190, 150, 130)  # the model's result elsewhere
    moved = pts + [0, 60]  # the model moved the face too far to line up: its result as it is
    monkeypatch.setattr(service, "face_points", lambda rgb: pts if rgb[0, 0, 0] == 170 else moved * [1, 1.4])
    assert service.keep_face(before, after) is after


def test_keep_face_does_not_put_a_cover_back(monkeypatch):
    import numpy as np
    pts = np.array([[160, 200], [240, 200], [200, 240], [170, 290], [230, 290]], dtype="float32")
    monkeypatch.setattr(service, "face_points", lambda rgb: pts)
    before = Image.new("RGB", (400, 500), (150, 120, 100))
    before.paste((10, 10, 10), (120, 150, 280, 225))  # sunglasses over the eyes
    after = Image.new("RGB", (400, 500), (150, 120, 100))  # the model took them off
    out = service.keep_face(before, after)
    assert sum(out.getpixel((160, 200))) > 200  # the eyes are the model's, not the dark glasses


def test_lift_shadows_brightens_the_shaded_side_only(monkeypatch):
    import numpy as np
    pts = np.array([[160, 200], [240, 200], [200, 240], [170, 290], [230, 290]], dtype="float32")
    im = Image.new("RGB", (400, 500), (200, 160, 130))
    im.paste((90, 70, 60), (0, 0, 200, 500))  # the left half in shadow
    monkeypatch.setattr(service, "face_points", lambda rgb: None)
    assert service.lift_shadows(im) is im  # no face: as it is
    monkeypatch.setattr(service, "face_points", lambda rgb: pts)
    out = service.lift_shadows(im)
    assert sum(out.getpixel((150, 250))) > sum(im.getpixel((150, 250))) + 30  # shaded cheek lifted, gently
    assert out.getpixel((10, 480)) == im.getpixel((10, 480))  # outside the face: unchanged
    assert abs(sum(out.getpixel((260, 250))) - sum(im.getpixel((260, 250)))) <= 6  # lit cheek: about the same


def test_portrait_runs_uncover_then_studio(env):
    _, calls = env
    with TestClient(service.app) as client:
        job = client.post("/v1/jobs", headers=A, data={"preset": "professional_portrait"},
                          files={"image": ("a.png", png((300, 500)), "image/png")}).json()
        assert wait_done(client, f"/v1/jobs/{job['id']}")["status"] == "succeeded"
    first, second = calls[-2:]
    prompt = lambda cmd: next(a for a in cmd if a.startswith("--prompt="))
    assert prompt(first).startswith("--prompt=Remove the hand") and "neutral" in prompt(first)  # ID look
    assert first[first.index("--image-paths") + 1].endswith("input.png")
    assert "hand" not in prompt(second) and "studio passport photo" in prompt(second)
    assert second[second.index("--image-paths") + 1].endswith("studio_in.png")
    assert not list(service.path_for(job["id"]).glob("*.png")) or \
        sorted(p.name for p in service.path_for(job["id"]).glob("*.png")) == ["output.png"]


def test_portrait_without_id_pose_keeps_the_face(env, monkeypatch):
    _, calls = env
    monkeypatch.setattr(service, "ID_POSE", False)
    kept = []
    monkeypatch.setattr(service, "keep_face", lambda before, after: kept.append(1) or after)
    with TestClient(service.app) as client:
        job = client.post("/v1/jobs", headers=A, data={"preset": "professional_portrait"},
                          files={"image": ("a.png", png((300, 500)), "image/png")}).json()
        assert wait_done(client, f"/v1/jobs/{job['id']}")["status"] == "succeeded"
    first = next(a for a in calls[-2] if a.startswith("--prompt="))
    assert first == "--prompt=" + service.UNCOVER_PROMPT and kept == [1]
