# GET.IMAGE

A private-by-deployment, self-hosted image editing and generation API for GET applications. The repository currently contains the initial single-node MVP; multi-worker production deployment is a separate milestone.

## Intended architecture

GET.RIDE and other trusted backends -> HTTPS API gateway -> job queue -> native Apple Silicon MLX workers -> private image storage. Run the API and a single worker on one Mac for the MVP. For production, use a central PostgreSQL queue with transactional claims, leased jobs and heartbeats, independent worker agents on two Mac mini M4 Pro 24 GB machines, and encrypted private storage backed by Synology. Do not share SQLite across a network filesystem. Keep the M6 available for CI and orchestration.

## Local model

Start with FLUX.2 Klein 4B (Apache-2.0) using MFLUX, natively on macOS. Begin with 4-bit quantization and modest resolutions, then benchmark quality, memory and latency. The 9B weights are not licensed for ordinary commercial use without an appropriate license. No cloud image inference is necessary after the model is cached; validate offline operation before relying on it. AI-generated portraits do not guarantee identity fidelity or official passport acceptance.

- [Model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- [MFLUX](https://github.com/mflux-community/mflux)
- [Editing instructions](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/README.md)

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
uvicorn service:app --host 127.0.0.1 --port 8700 --workers 1
```

Generate an independent random secret of at least 32 characters per app. The example placeholder must not be used in deployment. The first model invocation may download weights; prewarm and pin a tested version before going live. Run only one server process per local data directory. GPU inference runs natively, not inside a Docker Desktop Linux VM.

## Running on the Mac mini (launchd + Cloudflare Tunnel)

On the Mac mini, from a clone of this repo (needs Homebrew Python 3.11+ and `brew install uv`):

```sh
./deploy/setup-mac.sh
```

This installs dependencies and MFLUX, writes a new `get.ride` app key to `~/.config/get-image/env` (mode 600, never committed) and installs the launchd agent `link.getcdn.image`, which keeps the API on `127.0.0.1:8700` (set `GET_IMAGE_PORT` in the env file to change it) across reboots and crashes. Logs go to `~/Library/Logs/get-image/api.log`. Re-run the script after pulling updates; restart with `launchctl kickstart -k gui/$(id -u)/link.getcdn.image`.

Public HTTPS is `https://image.getcdn.link`, served by the `GET.route Mac` Cloudflare Tunnel on Mac-Mini-7, which forwards to `http://localhost:8700`. No port is opened on the Mac. The API stays bound to localhost; only callers holding an app key can use the job endpoints.

## Console

`https://image.getcdn.link/admin` is the admin console, laid out like the get.ocr, get.ekyc and get.sms consoles: API clients (create and revoke app keys, usage per client, activity log), Try it (make an image from the browser), Jobs (status of recent jobs, never prompts or images) and Integrate (example calls).

Sign-in is Cloudflare Access with a one-time code sent by email (application "get.image console"). Access only proves the person owns the email; the console's People tab decides who gets in, with roles viewer (look, Try it), admin (also API clients) and owner (also People). Owners are set on the Mac mini. The service verifies the Access login token itself, so the console stays closed even if a request reaches the Mac without passing Access. Turn it on by adding these lines to `~/.config/get-image/env` and re-running `./deploy/setup-mac.sh`:

```sh
GET_IMAGE_ACCESS_TEAM=noisy-union-cf27.cloudflareaccess.com
GET_IMAGE_ACCESS_AUD=<the application's AUD tag from Zero Trust, Access, Applications>
GET_IMAGE_CONSOLE_OWNERS=you@example.com
```

Without the first two `/admin` answers 404; without an owner nobody gets in. Keys made in the console are stored only as SHA-256 hashes and work alongside the keys in `GET_IMAGE_APP_KEYS`. Images made in Try it belong to the signed-in person and are not visible to apps or other people.

## API

All job endpoints require `Authorization: Bearer <app-key>`. Only trusted application backends hold app keys; never embed them in Flutter/mobile clients. Each job is private to its owning app.

```sh
curl -X POST http://127.0.0.1:8700/v1/jobs \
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
