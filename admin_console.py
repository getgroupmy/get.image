"""GET console endpoints. Admin token stays in browser memory, never local storage."""
import hashlib
import os
import re
import secrets
import time
from pathlib import Path

from fastapi import Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response

def admin(authorization: str = Header(default="")):
    configured = os.environ.get("GET_IMAGE_ADMIN_TOKEN", "")
    provided = authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else ""
    if len(configured) < 32 or not secrets.compare_digest(configured.encode(), provided.encode()):
        raise HTTPException(401, "Invalid admin token")

def install_admin(app):
    import service as svc
    static = Path(__file__).parent / "static"

    @app.get("/admin", include_in_schema=False)
    def console():
        return FileResponse(static / "admin.html", headers={
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"})

    @app.get("/admin/console.js", include_in_schema=False)
    def javascript():
        return FileResponse(static / "console.js", media_type="application/javascript",
                            headers={"X-Content-Type-Options":"nosniff"})

    def audit(c, action, subject):
        c.execute("INSERT INTO audit(at,action,subject) VALUES(?,?,?)", (time.time(), action, subject))

    @app.get("/admin/api/overview", dependencies=[Depends(admin)])
    def overview():
        with svc.db() as c:
            counts = {r["status"]: r["n"] for r in c.execute("SELECT status, count(*) n FROM jobs GROUP BY status")}
            clients = c.execute("SELECT count(*) FROM clients WHERE enabled=1").fetchone()[0]
        return {"counts": counts, "clients": clients + len(svc.KEYS), "worker": svc.health()}

    @app.get("/admin/api/apps", dependencies=[Depends(admin)])
    def apps():
        with svc.db() as c:
            rows = [dict(r) for r in c.execute("SELECT name,enabled FROM clients ORDER BY name")]
        return rows + [{"name": name, "enabled": 1, "configured": True} for name in svc.KEYS]

    @app.post("/admin/api/apps", dependencies=[Depends(admin)])
    def create_app(name: str = Form(...)):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", name) or name in svc.KEYS:
            raise HTTPException(400, "Invalid or reserved application name")
        token = "gi_" + secrets.token_urlsafe(32)
        with svc.db() as c:
            c.execute("BEGIN IMMEDIATE")
            if c.execute("SELECT 1 FROM clients WHERE name=?", (name,)).fetchone():
                raise HTTPException(409, "Application already exists")
            c.execute("INSERT INTO clients(name,key_hash) VALUES(?,?)", (name, hashlib.sha256(token.encode()).hexdigest()))
            audit(c, "app.created", name)
        return {"name": name, "key": token}

    @app.post("/admin/api/apps/{name}/rotate", dependencies=[Depends(admin)])
    def rotate(name: str):
        token = "gi_" + secrets.token_urlsafe(32)
        with svc.db() as c:
            if not c.execute("UPDATE clients SET key_hash=? WHERE name=?", (hashlib.sha256(token.encode()).hexdigest(), name)).rowcount:
                raise HTTPException(404, "App not found")
            audit(c, "app.rotated", name)
        return {"name": name, "key": token}

    @app.post("/admin/api/apps/{name}/enabled", dependencies=[Depends(admin)])
    def enabled(name: str, value: bool = Form(...)):
        with svc.db() as c:
            if not c.execute("UPDATE clients SET enabled=? WHERE name=?", (int(value), name)).rowcount:
                raise HTTPException(404, "App not found")
            audit(c, "app.enabled" if value else "app.disabled", name)
        return {"enabled": value}

    @app.get("/admin/api/jobs", dependencies=[Depends(admin)])
    def jobs():
        with svc.db() as c:
            return [dict(r) for r in c.execute("SELECT id,owner,preset,status,created FROM jobs ORDER BY created DESC LIMIT 200")]

    @app.get("/admin/api/jobs/{job_id}/image", dependencies=[Depends(admin)])
    def image(job_id: str):
        with svc.db() as c:
            row = c.execute("SELECT owner FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                raise HTTPException(404, "Job not found")
            audit(c, "image.viewed", job_id)
        return svc.result(job_id, row["owner"])

    @app.delete("/admin/api/jobs/{job_id}", dependencies=[Depends(admin)], status_code=204)
    def delete(job_id: str):
        with svc.db() as c:
            row = c.execute("SELECT owner FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Job not found")
        svc.delete(job_id, row["owner"])
        with svc.db() as c:
            audit(c, "job.deleted", job_id)
        return Response(status_code=204)

    @app.post("/admin/api/try", dependencies=[Depends(admin)], status_code=202)
    def playground(preset: str = Form("custom_edit"), prompt: str = Form(""), image: UploadFile | None = File(None)):
        job = svc.submit(preset, prompt, image, "__console__")
        with svc.db() as c:
            audit(c, "job.test", job["id"])
        return job

    @app.get("/admin/api/audit", dependencies=[Depends(admin)])
    def audit_log():
        with svc.db() as c:
            return [dict(r) for r in c.execute("SELECT at,action,subject FROM audit ORDER BY id DESC LIMIT 200")]

    @app.get("/guide", include_in_schema=False)
    def guide():
        return RedirectResponse("/docs")
