# GET.IMAGE

A private-by-deployment, self-hosted image editing and generation API for GET applications. The repository currently contains the initial single-node MVP; multi-worker production deployment is a separate milestone.

## Intended architecture

GET.RIDE and other trusted backends -> HTTPS API gateway -> job queue -> native Apple Silicon MLX workers -> private image storage. Run the API and a single worker on one Mac for the MVP. For production, use a central PostgreSQL queue with transactional claims, leased jobs and heartbeats, independent worker agents on two Mac mini M4 Pro 24 GB machines, and encrypted private storage backed by Synology. Do not share SQLite across a network filesystem. Keep the M6 available for CI and orchestration.

## Local model

Start with FLUX.2 Klein 4B (Apache-2.0) using MFLUX, natively on macOS. Begin with 4-bit quantization and modest resolutions, then benchmark quality, memory and latency. The 9B weights are not licensed for ordinary commercial use without an appropriate license. No cloud image inference is necessary after the model is cached; validate offline operation before relying on it. AI-generated portraits do not guarantee identity fidelity or official passport acceptance.

- [Model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- [MFLUX](https://github.com/mflux-community/mflux)
- [Editing instructions](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/README.md)

## Mac mini M6 deployment

GET.IMAGE uses native macOS inference, default loopback port **8520**. A cross-repository audit found no existing assignment for 8520; this does not verify live listeners. Before installation run `lsof -nP -iTCP:8520 -sTCP:LISTEN`. Never stop an unrelated service. Configure the existing Mac Cloudflare tunnel with `image.getcdn.link` → `http://127.0.0.1:8520` and protect `/admin*` with Cloudflare Access. Keep the API on loopback; do not forward a router port.

The M6 is the only planned inference host. One worker initially; process restart is not machine failover. Keep active SQLite on local SSD. Back up encrypted data to Synology, not a live SQLite file over SMB. Benchmark against the M6's existing services and CI.

## MVP setup

Use Python 3.11+ on Apple Silicon. Install the API dependencies and native MFLUX CLI:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uv tool install mflux
export PATH="$HOME/.local/bin:$PATH"
export GET_IMAGE_APP_KEYS='{"get.ride":"REPLACE_WITH_A_LONG_RANDOM_SECRET"}'
export GET_IMAGE_DATA="$HOME/.get-image"
uvicorn service:app --host 127.0.0.1 --port 8520 --workers 1
```

Generate an independent random secret of at least 32 characters per app. The example placeholder must not be used in deployment. The first model invocation may download weights; prewarm and pin a tested version before going live. Run only one server process per local data directory. GPU inference runs natively, not inside a Docker Desktop Linux VM.

## API

All job endpoints require `Authorization: Bearer <app-key>`. Only trusted application backends hold app keys; never embed them in Flutter/mobile clients. Each job is private to its owning app.

```sh
curl -X POST http://127.0.0.1:8520/v1/jobs \
  -H "Authorization: Bearer $GET_RIDE_IMAGE_KEY" \
  -F 'preset=professional_portrait' \
  -F 'image=@portrait.jpg'
```

For custom edits use `preset=custom_edit` and `prompt=...` with an image. For text-to-image use `preset=generate` and `prompt=...` without an image. Other presets: `white_background`. Poll `GET /v1/jobs/{id}`; retrieve the result from `GET /v1/jobs/{id}/image` after success. Delete completed or queued jobs with `DELETE /v1/jobs/{id}`. Health: `GET /health`. Generated portraits are explicitly marked as AI generated in job metadata.

## Production gates (not implemented by the initial MVP)

- Per-app quotas, per-end-user authorisation, consent, retention TTL, encrypted storage and backup/deletion policies; do not expose the development server directly to the internet.
- Separate identity-document workflow: non-generative cropping and background replacement with no face alteration; preserve the original for KYC, require recapture when source pose or eyes do not meet requirements. Never use generative output for verification or official identity documents.
- Dedicated worker authentication, shared transactional queue, retries, dead-letter handling, idempotency, signed callbacks, monitoring and audit events.
- Content and abuse controls; independent model quality, identity fidelity, memory and concurrency evaluation. Human review before replacing profile photos.
- Admin dashboard, app registration and key rotation, deployment via launchd and an HTTPS gateway, CI and automated tests.
- Make the repository private if proprietary; never commit images, app credentials or model caches.

The MVP is for trusted internal testing only, not production or KYC. No real user photo should be committed to this repository.
