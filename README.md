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

### Favourites and faces

Star the results you like: they become favourites in Try it (preset, model, face and your instructions), so a good recipe can be reused.

The model does not learn from use by itself. To make it keep a person's real face, use the **Faces** tab: add 15–30 real photos of the person (only yourself, or someone who agreed), then Train. get.image runs `mflux-train` on the Mac mini to make a LoRA add-on for FLUX.2 Klein (trained on `flux2-klein-base-4b`, about 8 GB more to download; `GET_IMAGE_TRAIN_STEPS` defaults to 1000). It takes several hours. Training saves a checkpoint every 5%; if get.image restarts (an update, a crash or a reboot), it resumes from the newest one. Image jobs go first: when one arrives, training stops, the job runs, and training resumes from its newest checkpoint, losing at most 5%. If training fails on memory, lower `GET_IMAGE_TRAIN_RESOLUTION` (default 768) to 512; `train.log` sits in the face's folder under `GET_IMAGE_DATA/faces/`. Then choose the face in Try it, for example with "Portrait from a trained face", which needs no photo. A few starred results can be added to a face's photos and the face trained again, so it learns the look you picked. Face photos and the trained add-on stay on the Mac mini until the face is deleted; they are never committed.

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

Call it at the public address, from the app's backend (for example a Supabase Edge Function). The service itself listens only on `127.0.0.1` on the Mac mini; the Cloudflare Tunnel carries `https://image.getcdn.link` to it, so nothing else needs to reach the Mac.

```sh
curl -X POST https://image.getcdn.link/v1/jobs \
  -H "Authorization: Bearer $GET_RIDE_IMAGE_KEY" \
  -F 'preset=professional_portrait' \
  -F 'callback_url=https://<project>.supabase.co/functions/v1/image-done' \
  -F 'image=@portrait.jpg'
```

### Redo a portrait with a comment

Portraits are cropped to passport framing first (7:9 like a 35x45 mm photo, head filling most of the height as passport rules ask, eyes about 45% from the top; `GET_IMAGE_FACE_FILL`, default 0.55, sets how much of the height the face fills, and 0.40 gives head and shoulders), using the real photo's pixels: OpenCV's YuNet detector (in `models/`) finds the face. If no face is found, the photo is used as sent. The model then only replaces the background with white and the clothes with neat dark clothing; it is not asked to change pose or expression, because that made it redraw the face as someone else. A tilted head is levelled first by turning the photo. The model then runs twice: first with only one short instruction, to remove anything covering the face or head (a hand, cap, hat, sunglasses, mask or hair across the face), then on that result for the studio look. One short instruction is followed far more often than the same words inside a longer one. By choice of the owner, the first pass also turns the head to face the camera with a neutral, closed-mouth expression, for an ID-photo look (`GET_IMAGE_ID_POSE`, default on). That redraws the face, so the result may not look exactly like the person, and the real features are then not put back; the result is framed again instead. Set `GET_IMAGE_ID_POSE=0` to keep the face as photographed. It is an ID-style profile picture only, never a real ID or passport photo. This doubles the time per portrait; `GET_IMAGE_TWO_PASS=0` makes it one pass, and `GET_IMAGE_UNCOVER_PROMPT` overrides the first instruction. Afterwards the real eyes, brows, nose and mouth are lined up and blended back over its result, so the face features stay the person's own. The model is asked for soft even studio light; the real features are put back in its light (their fine detail from the photo, the smooth light and colour from the result), so the photo's shadows do not come back with them. Shadow that is left is then evened out with real pixels, brightening each colour by the same factor so detail and skin colour are kept (`GET_IMAGE_SHADOW_LIFT`, 0 to 1, default 0.6; at most 1.8 times brighter). Other distractions (hair across the face, earphones, jewellery, objects, other people) are removed by the model. A head turned sideways or up and down is not turned to face forward: that needs the face redrawn, which changes who it looks like, so the photo has to be taken facing the camera. Where a covering was taken off (the eyes or mouth differ a lot from the photo), the model's eyes or mouth are kept there instead, so the cover is not put back; those features are then the model's guess. If the model moved the face too far to line up, its result is kept as it is.

To redo a portrait, send `preset=professional_portrait` with the real photo as `image` and, optionally, the person's own request as `comment` (up to 200 characters, one line, e.g. "lighter shirt"). get.image writes the instruction: apply the comment and do not change facial features. Do not send the earlier AI portrait: a `reference` sent with `professional_portrait` is accepted but ignored, because the model copied the face from it, so a wrong result kept coming back. Apps should not write their own model instructions; improvements to this wording then reach every app. `reference` still works with `custom_edit`, where `prompt` is the whole instruction. Limits on how often a person may redo are the app's to enforce.

### Feedback

`POST /v1/jobs/{id}/feedback` with `kept` (`true` or `false`: did the person keep the result) and an optional `comment` (up to 500 characters). It works after the job is deleted, the last answer for a job wins, and it stores text only: no image, no prompt. Feedback is kept for 180 days and shows in the console's Feedback tab, to tune the portrait instruction. Photos go to the study endpoint below, and only with the person's consent.

### Study photos (with consent)

`POST /v1/study`, multipart, from the app's backend: `job_id` (a job of this app), `subject` (the app's opaque id for the person: 16–128 letters, digits, `-` or `_`, such as a salted hash; never a name, phone or ID number), `consent=true` (required: this person agreed to their photos being used to improve portraits), `consent_version` (optional, up to 40 characters, e.g. the date of the consent text), `kept` (`true`/`false`), `comment` (optional, up to 500 characters), `original` (the real portrait) and `result` (the AI picture), each JPEG, PNG or WEBP up to 10 MB. Up to 50 entries per subject. Answers 201 with `{"id", "delete_after_days": 90}`.

`DELETE /v1/study?subject=...` deletes everything kept for that person from this app, for example when their account is erased; it answers `{"deleted": n}`.

Study photos are stored only on the Mac mini under `GET_IMAGE_DATA/study/`, never committed, and deleted after 90 days (checked hourly). Owners see them in the console's Feedback tab and can delete a person there; admins and other roles cannot see them. They are used to check and tune the portrait instruction, for example as a test set showing whether faces stay the same; face training stays per person, in Faces.

### Callbacks

Pass `callback_url` and get.image POSTs to it when the job finishes, instead of the app checking each job. The URL must be HTTPS on an allowed host: `GET_IMAGE_CALLBACK_HOSTS` in the env file, comma-separated, a leading dot allowing subdomains (default `.supabase.co`). get.image tries up to four times (at once, then after 10 s, 1 min and 5 min) until it gets a 2xx answer, does not follow redirects, and forgets the URL afterwards. A job cut off by a restart is reported as `failed`.

The body is JSON:

```json
{"event": "job.finished", "id": "…", "preset": "professional_portrait", "status": "succeeded",
 "ai_generated": true, "official_id_eligible": false, "result": "/v1/jobs/…/image", "finished_at": "2026-12-07T10:00:00Z"}
```

`status` is `succeeded` or `failed`. Each app may have 10 jobs queued or running; beyond that `POST /v1/jobs` answers 429, so retry later. Jobs go one at a time, about a minute each; face training pauses while they run. On success, download the image from `https://image.getcdn.link` + `result` with the app key. The callback carries no image and no prompt.

Check every callback before trusting it. `X-GetImage-Signature` is `sha256=` + the hex HMAC-SHA256 of `<X-GetImage-Timestamp>.<raw body>`, keyed with the hex SHA-256 of your app key. Reject it if the signature does not match or the timestamp is more than 5 minutes old. In a Supabase Edge Function:

```ts
const enc = new TextEncoder();
const hex = (b: ArrayBuffer) => [...new Uint8Array(b)].map(x => x.toString(16).padStart(2, "0")).join("");
async function fromGetImage(req: Request, appKey: string): Promise<any | null> {
  const body = await req.text();
  const stamp = req.headers.get("x-getimage-timestamp") ?? "";
  if (Math.abs(Date.now() / 1000 - Number(stamp)) > 300) return null;
  const secret = hex(await crypto.subtle.digest("SHA-256", enc.encode(appKey)));
  const key = await crypto.subtle.importKey("raw", enc.encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const expected = "sha256=" + hex(await crypto.subtle.sign("HMAC", key, enc.encode(`${stamp}.${body}`)));
  const got = req.headers.get("x-getimage-signature") ?? "";
  if (got.length !== expected.length) return null;
  let diff = 0;
  for (let i = 0; i < got.length; i++) diff |= got.charCodeAt(i) ^ expected.charCodeAt(i);
  return diff === 0 ? JSON.parse(body) : null;
}
```

Answer 2xx quickly; a job id can arrive twice if an answer was lost, so handle it idempotently. Polling `GET /v1/jobs/{id}` keeps working for apps that do not use callbacks.

For custom edits use `preset=custom_edit` and `prompt=...` with an image. For text-to-image use `preset=generate` and `prompt=...` without an image. Other presets: `white_background`. Poll `GET /v1/jobs/{id}`; retrieve the result from `GET /v1/jobs/{id}/image` after success. Delete completed or queued jobs with `DELETE /v1/jobs/{id}`. Health: `GET /health`. Generated portraits are explicitly marked as AI generated in job metadata.

## Production gates (not implemented by the initial MVP)

- Per-app quotas, per-end-user authorisation, consent, retention TTL, encrypted storage and backup/deletion policies; do not expose the development server directly to the internet.
- Separate identity-document workflow: non-generative cropping and background replacement with no face alteration; preserve the original for KYC, require recapture when source pose or eyes do not meet requirements. Never use generative output for verification or official identity documents.
- Dedicated worker authentication, shared transactional queue, retries, dead-letter handling, idempotency, monitoring and audit events.
- Content and abuse controls; independent model quality, identity fidelity, memory and concurrency evaluation. Human review before replacing profile photos.
- Admin dashboard, app registration and key rotation, deployment via launchd and an HTTPS gateway, CI and automated tests.
- Make the repository private if proprietary; never commit images, app credentials or model caches.

The MVP is for trusted internal testing only, not production or KYC. No real user photo should be committed to this repository.
