import io
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import service


def test_job_lifecycle(tmp_path, monkeypatch):
    key_a, key_b = "a" * 40, "b" * 40
    monkeypatch.setenv("GET_IMAGE_APP_KEYS", json.dumps({"get.ride": key_a, "other": key_b}))
    monkeypatch.setattr(service, "ROOT", tmp_path)
    calls = []

    def fake_inference(cmd, **kwargs):
        calls.append(cmd)
        output = Path(cmd[cmd.index("--output") + 1])
        Image.new("RGB", (768, 992), "white").save(output)

    monkeypatch.setattr(service.subprocess, "run", fake_inference)
    a = {"Authorization": "Bearer " + key_a}
    b = {"Authorization": "Bearer " + key_b}
    source = io.BytesIO()
    Image.new("RGB", (128, 128), "black").save(source, format="PNG")
    with TestClient(service.app) as client:
        assert client.post("/v1/jobs", data={"preset": "generate", "prompt": "test"}).status_code == 401
        invalid = client.post("/v1/jobs", headers=a, data={"preset": "custom_edit", "prompt": "test"},
                              files={"image": ("bad.png", b"not an image", "image/png")})
        assert invalid.status_code == 400
        created = client.post("/v1/jobs", headers=a, data={"preset": "professional_portrait"},
                              files={"image": ("source.png", source.getvalue(), "image/png")})
        assert created.status_code == 202
        job = created.json()["id"]
        path = "/v1/jobs/" + job
        assert client.get(path, headers=b).status_code == 404
        assert client.get(path + "/image", headers=b).status_code == 404
        for _ in range(100):
            state = client.get(path, headers=a).json()
            if state["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.05)
        assert state["status"] == "succeeded"
        assert state["official_id_eligible"] is False
        result = client.get(path + "/image", headers=a)
        assert result.status_code == 200
        assert result.headers["X-AI-Generated"] == "true"
        assert Image.open(io.BytesIO(result.content)).size == (700, 900)
        assert calls[0][0] == "mflux-generate-flux2-edit"
        assert not (tmp_path / job / "input.png").exists()
        assert client.delete(path, headers=b).status_code == 404
        assert client.delete(path, headers=a).status_code == 204
        assert client.get(path, headers=a).status_code == 404
        assert not (tmp_path / job).exists()
