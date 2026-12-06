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
