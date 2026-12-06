import io
import json
import sqlite3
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

    def fake_model(cmd, cwd):
        calls.append(cmd)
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
        assert Image.open(io.BytesIO(result.content)).size == (700, 900)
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


# --- Console at /admin, behind Cloudflare Access ---

from cryptography.hazmat.primitives.asymmetric import rsa
import jwt as pyjwt

TEAM, AUD = "team.cloudflareaccess.com", "aud-tag-123"
SIGNING_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class FakeJwks:
    def get_signing_key_from_jwt(self, token):
        class K:
            key = SIGNING_KEY.public_key()
        return K()


def access_token(email="owner@example.com", aud=AUD, iss=f"https://{TEAM}", exp=3600, key=SIGNING_KEY):
    now = int(time.time())
    return pyjwt.encode({"email": email, "aud": [aud], "iss": iss, "iat": now, "exp": now + exp}, key, algorithm="RS256")


def signed_in(email="owner@example.com", changing=False):
    h = {"Cf-Access-Jwt-Assertion": access_token(email)}
    if changing:
        h["X-Requested-With"] = "get-image"
    return h


@pytest.fixture
def console(env, monkeypatch):
    monkeypatch.setenv("GET_IMAGE_ACCESS_TEAM", TEAM)
    monkeypatch.setenv("GET_IMAGE_ACCESS_AUD", AUD)
    monkeypatch.setenv("GET_IMAGE_CONSOLE_OWNERS", "Owner@Example.com")
    monkeypatch.setattr(service, "access_jwks", lambda team: FakeJwks())
    return env


def test_console_hidden_without_access_config(env):
    with TestClient(service.app) as client:
        assert client.get("/admin", headers=signed_in()).status_code == 404
        assert client.get("/admin/api/overview", headers=signed_in()).status_code == 404


def test_console_requires_valid_access_token(console):
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with TestClient(service.app) as client:
        assert client.get("/admin").status_code == 403
        for bad in (access_token(aud="other-app"), access_token(iss="https://evil.example"),
                    access_token(exp=-60), access_token(key=other_key), "not-a-token"):
            assert client.get("/admin", headers={"Cf-Access-Jwt-Assertion": bad}).status_code == 403
        page = client.get("/admin", headers=signed_in())
        assert page.status_code == 200
        assert "GET IMAGE" in page.text
        assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
        assert client.get("/admin/api/overview", headers=signed_in()).json()["user"] == "owner@example.com"


def test_console_clients_create_use_revoke(console):
    with TestClient(service.app) as client:
        # Changes need the console's own header, so other sites cannot make them.
        assert client.post("/admin/api/clients", headers=signed_in(), data={"name": "get.apad"}).status_code == 403
        assert client.post("/admin/api/clients", headers=signed_in(changing=True), data={"name": "Bad Name!"}).status_code == 400
        assert client.post("/admin/api/clients", headers=signed_in(changing=True), data={"name": "get.ride"}).status_code == 400
        made = client.post("/admin/api/clients", headers=signed_in(changing=True), data={"name": "get.apad"})
        assert made.status_code == 201
        key, cid = made.json()["api_key"], made.json()["id"]
        assert client.post("/admin/api/clients", headers=signed_in(changing=True), data={"name": "get.apad"}).status_code == 409
        auth = {"Authorization": "Bearer " + key}
        job = client.post("/v1/jobs", headers=auth, data={"preset": "generate", "prompt": "secret prompt"})
        assert job.status_code == 202
        assert wait_done(client, "/v1/jobs/" + job.json()["id"], auth)["status"] == "succeeded"
        overview = client.get("/admin/api/overview", headers=signed_in()).json()
        apad = next(c for c in overview["clients"] if c["name"] == "get.apad")
        assert apad["jobs"] == 1 and apad["key_prefix"] == key[:9]
        assert "api_key" not in apad
        assert any(c["name"] == "get.ride" and c["from_config"] for c in overview["clients"])
        assert overview["stats"]["succeeded"] == 1
        # Jobs list shows status, never the prompt.
        jobs = client.get("/admin/api/jobs", headers=signed_in())
        assert jobs.json()["jobs"][0]["client"] == "get.apad"
        assert "secret prompt" not in jobs.text
        assert client.delete("/admin/api/clients/" + cid, headers=signed_in(changing=True)).status_code == 204
        assert client.get("/v1/jobs/" + job.json()["id"], headers=auth).status_code == 401
        actions = [a["action"] for a in client.get("/admin/api/overview", headers=signed_in()).json()["audit"]]
        assert actions == ["client.revoked", "client.created"]


def test_console_try_it_is_private_per_person(console):
    with TestClient(service.app) as client:
        made = client.post("/admin/api/try", headers=signed_in(changing=True), data={"preset": "white_background"},
                           files={"image": ("s.png", png(), "image/png")})
        assert made.status_code == 202
        job = made.json()["id"]
        for _ in range(100):
            mine = client.get("/admin/api/try", headers=signed_in()).json()["jobs"]
            if mine[0]["status"] == "succeeded":
                break
            time.sleep(0.05)
        assert mine[0]["result"] == f"/admin/api/try/{job}/image"
        assert client.get(mine[0]["result"], headers=signed_in()).headers["content-type"] == "image/png"
        # Another person on the list and an app key cannot see it.
        assert client.post("/admin/api/people", headers=signed_in(changing=True),
                           data={"email": "other@example.com", "role": "viewer"}).status_code == 201
        assert client.get("/admin/api/try", headers=signed_in("other@example.com")).json()["jobs"] == []
        assert client.get(mine[0]["result"], headers=signed_in("other@example.com")).status_code == 404
        assert client.get("/v1/jobs/" + job, headers=A).status_code == 404
        # Console jobs are listed as "console" and kept out of the app totals.
        assert client.get("/admin/api/jobs", headers=signed_in()).json()["jobs"][0]["client"] == "console"
        assert client.get("/admin/api/overview", headers=signed_in()).json()["stats"]["jobs"] == 0
        assert client.delete("/admin/api/try/" + job, headers=signed_in()).status_code == 403
        assert client.delete("/admin/api/try/" + job, headers=signed_in(changing=True)).status_code == 204
        assert client.get("/admin/api/try", headers=signed_in()).json()["jobs"] == []


def test_deleting_queued_job_marks_usage_cancelled(console, no_worker):
    with TestClient(service.app) as client:
        job = client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x"}).json()["id"]
        assert client.delete("/v1/jobs/" + job, headers=A).status_code == 204
        assert client.get("/admin/api/jobs", headers=signed_in()).json()["jobs"][0]["status"] == "cancelled"


def test_people_page_controls_who_gets_in(console):
    with TestClient(service.app) as client:
        stranger = signed_in("stranger@example.com")
        page = client.get("/admin", headers=stranger)
        assert page.status_code == 403
        assert "stranger@example.com" in page.text and "not on the console" in page.text
        assert client.get("/admin/api/overview", headers=stranger).status_code == 403
        assert client.post("/admin/api/try", headers=signed_in("stranger@example.com", changing=True),
                           data={"preset": "generate", "prompt": "x"}).status_code == 403

        add = lambda email, role, who="owner@example.com": client.post(
            "/admin/api/people", headers=signed_in(who, changing=True), data={"email": email, "role": role})
        assert client.post("/admin/api/people", headers=signed_in(), data={"email": "v@example.com"}).status_code == 403
        assert add("not-an-email", "viewer").status_code == 400
        assert add("v@example.com", "superuser").status_code == 400
        assert add("owner@example.com", "viewer").status_code == 400
        assert add("V@Example.com", "viewer").status_code == 201
        assert add("a@example.com", "admin").status_code == 201

        # A viewer may look and try images, but not change clients or people.
        viewer = signed_in("v@example.com")
        assert client.get("/admin", headers=viewer).status_code == 200
        assert client.get("/admin/api/overview", headers=viewer).json()["role"] == "viewer"
        assert client.post("/admin/api/try", headers=signed_in("v@example.com", changing=True),
                           data={"preset": "generate", "prompt": "x"}).status_code == 202
        assert client.post("/admin/api/clients", headers=signed_in("v@example.com", changing=True),
                           data={"name": "nope"}).status_code == 403
        # An admin may manage API clients, but only owners manage people.
        assert client.post("/admin/api/clients", headers=signed_in("a@example.com", changing=True),
                           data={"name": "by.admin"}).status_code == 201
        assert client.get("/admin/api/people", headers=signed_in("a@example.com")).status_code == 403
        assert add("x@example.com", "viewer", who="a@example.com").status_code == 403

        people = client.get("/admin/api/people", headers=signed_in()).json()
        assert people["owners"] == ["owner@example.com"]
        assert [(x["email"], x["role"]) for x in people["people"]] == [("v@example.com", "viewer"), ("a@example.com", "admin")]
        assert people["people"][0]["last_seen_at"] is not None

        # Changing a role and removing someone take effect on their next request.
        assert add("v@example.com", "admin").status_code == 201
        assert client.get("/admin/api/overview", headers=viewer).json()["role"] == "admin"
        assert client.delete("/admin/api/people/v@example.com", headers=signed_in()).status_code == 403
        assert client.delete("/admin/api/people/v@example.com", headers=signed_in(changing=True)).status_code == 204
        assert client.get("/admin/api/overview", headers=viewer).status_code == 403
        assert client.delete("/admin/api/people/v@example.com", headers=signed_in(changing=True)).status_code == 404
        actions = [a["action"] for a in client.get("/admin/api/overview", headers=signed_in()).json()["audit"]]
        assert actions[:3] == ["person.removed", "person.role_changed", "client.created"]


def test_console_without_owners_lets_nobody_in(env, monkeypatch):
    monkeypatch.setenv("GET_IMAGE_ACCESS_TEAM", TEAM)
    monkeypatch.setenv("GET_IMAGE_ACCESS_AUD", AUD)
    monkeypatch.delenv("GET_IMAGE_CONSOLE_OWNERS", raising=False)
    monkeypatch.setattr(service, "access_jwks", lambda team: FakeJwks())
    with TestClient(service.app) as client:
        assert client.get("/admin", headers=signed_in()).status_code == 403
        assert client.get("/admin/api/overview", headers=signed_in()).status_code == 403
        # The app API keeps working.
        assert client.post("/v1/jobs", headers=A, data={"preset": "generate", "prompt": "x"}).status_code == 202
