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

`https://image.getcdn.link/admin` is the admin console, laid out like the get.sms console: Overview, Apps (create and revoke API keys, usage, example calls), Try it (make an image from the browser; custom edits can take a second image to copy from, e.g. "use the beard from image 2"), Jobs (status only, never prompts or images), Users, Audit, Changelog (update get.image from the page) and Account (change your password).

### Models, favourites and faces

Try it can run two models. **FLUX.2 Klein 4B** (default, Apache 2.0) is fast and can use a trained face. **FLUX 3 Image Klein** is newer and sharper, takes several minutes per image, needs about 20 GB of downloads on first use and runs at 6-bit (`GET_IMAGE_FLUX3_QUANTIZE`) so it fits a 24 GB Mac. Its weights are under the FLUX Kommunity License: commercial use only below US$5M yearly revenue. `GET_IMAGE_MODEL` picks the model the API uses.

Star the results you like: they become favourites in Try it (preset, model, face and your instructions), so a good recipe can be reused.

The model does not learn from use by itself. To make it keep a person's real face, use the **Faces** tab: add 15–30 real photos of the person (only yourself, or someone who agreed), then Train. get.image runs `mflux-train` on the Mac mini to make a LoRA add-on for FLUX.2 Klein (trained on `flux2-klein-base-4b`, about 8 GB more to download; `GET_IMAGE_TRAIN_STEPS` defaults to 1000). It runs when no image job is waiting and takes several hours; image jobs started meanwhile wait. If training fails on memory, lower `GET_IMAGE_TRAIN_RESOLUTION` (default 768) to 512; `train.log` sits in the face's folder under `GET_IMAGE_DATA/faces/`. Then choose the face in Try it, for example with "Portrait from a trained face", which needs no photo. A few starred results can be added to a face's photos and the face trained again, so it learns the look you picked. Face photos and the trained add-on stay on the Mac mini until the face is deleted; they are never committed.

Two layers of sign-in, as on get.sms: Cloudflare Access (application "get.image console", policy "GET.route admins") guards the path, and the service also verifies the Access login token itself; then console users sign in with a username and password. Roles: owner (everything, including users and updates), admin (everything except users and updates), operator (Try it and jobs), auditor (read only). Passwords are stored as scrypt hashes; sessions are signed cookies (12 hours, or 30 days with "Keep me signed in").

Create the first owner, or reset anyone's password, on the Mac mini:

```sh
./deploy/add-console-user.sh kabeer
```

Access is turned on by these lines in `~/.config/get-image/env` (without them the console relies on its own sign-in only):

```sh
GET_IMAGE_ACCESS_TEAM=noisy-union-cf27.cloudflareaccess.com
GET_IMAGE_ACCESS_AUD=<the application's AUD tag from Zero Trust, Access, Applications>
```

Model settings, also in the env file: `GET_IMAGE_QUANTIZE` (default 8; 4 is faster but loses more of the person's detail), `GET_IMAGE_STEPS` (default 4) and `GET_IMAGE_PORTRAIT_PROMPT` (replaces the professional portrait instruction; name only what should change, because features you describe get exaggerated).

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
