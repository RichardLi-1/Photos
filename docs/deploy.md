# Deploying the public demo

The product runs on users' devices. The hosted demo is a showcase of search on **licensed PASS photos** (YFCC100M, CC BY 2.0 per photo; see [data-and-licenses.md](data-and-licenses.md)). It is torch-free (int8 ONNX text tower, int8 vectors, precomputed same-place space): about 350 MB RAM, 50 ms per query on an M4, and a 0.55 GB image plus about 10 KB per photo. Numbers and how they were measured: `search/demo/measure.py`, `search/demo/results/`.

**Pick:** **Google Cloud Run** (scale to zero, 1 vCPU / 1 GiB). Fallback: **Fly.io** shared-cpu-1x 1 GB with auto-stop.

| Monthly cost (20k photos; a visit = 10 searches + 150 thumbnails ≈ 2 MB) | 1k visits | 50k visits |
|---|---|---|
| Cloud Run (free tier covers CPU and requests; egress about $0.12/GB, unverified) | ≈ $0.2 | ≈ $15 (≈ $3 with thumbnails on R2) |
| Fly.io 1 GB, auto-stop (egress $0.02/GB in NA/EU) | ≈ $1 | ≈ $9 |
| HF Spaces Docker (needs PRO since 2026) | $9 | $9 |

**Steps** (Mac, one heavy job at a time, keep 10 GB free):
1. `cd search && .venv/bin/python experiments/fetch_pass.py --out data/pass --n 20000 --tars 0-9 --geonames`. Streams about 2.5 GB, writes about 0.6 GB, takes about 1 h at Zenodo's ~0.8 MB/s, and can be resumed.
2. `PHOTOSEARCH_INDEX=data/index-pass .venv/bin/python index.py data/pass/images=pass` runs OCR and SigLIP2, guarded.
3. `.venv/bin/python demo/build_bundle.py --index data/index-pass --credits data/pass/credits.csv --out ../demo-bundle`. This ships Same place as precomputed int8 Z from `hotel_head.pt`; the head's weights are not shipped. Its Hotels-50K training data is still unverified, so add `--head none` until that is cleared.
4. `python3 search/demo/stage.py --bundle demo-bundle --out build/demo --target cloudrun`, or `--target fly` / `--target hf`.
5. Deploy one of these:
   - **Cloud Run:** run `gcloud run deploy photos-demo --source build/demo --region us-central1 --memory 1Gi --cpu 1 --concurrency 8 --min-instances 0 --max-instances 2 --cpu-boost --allow-unauthenticated --env-vars-file build/demo/cloudrun.env.yaml`. Then set a billing budget alert.
   - **Fly:** `cd build/demo && fly launch --no-deploy --copy-config --name <app>`, then edit `DEMO_ALLOWED_HOSTS`, then `fly deploy`.
   - **HF:** `hf upload <user>/<space> build/demo . --repo-type space`, then set the Variables listed in its README.
6. Check that `DEMO_ALLOWED_HOSTS` includes the real hostname (any other Host gets 421). On Cloud Run, deploy once with `DEMO_IP_DEBUG=1` and confirm that `X-Demo-Client-Key` shows your own IP.

To offload thumbnails, run `stage.py --export-thumbs DIR`, upload them to an R2 bucket on a custom domain (r2.dev is rate-limited), set `DEMO_THUMB_BASE_URL`, and stage with `--no-thumbs`.

**Off in the demo, and why:**
- **Ask:** needs a local VLM on a Mac (MLX). It falls back to plain search results with a note.
- **Search by uploaded photo:** this would upload visitors' photos, and the image tower would add 97 MB. "More like this" and "Same place" still work on demo photos.
- **Cleanup suggestions:** they need image stats computed on the device.
- **OCR:** precomputed on the Mac (Apple Vision); the server never runs it.

**Agent changes go to a private sandbox per visitor:**
- The first time the agent changes something for a visitor (an album, trash, restore or purge), the server gives that visitor a private copy of the library database (about 1.5 MB). Their albums and trash live only there. Their search, browse, "More like this" and album views hide the photos they trashed. Other visitors never see any of it, and the shared library never changes.
- A sandbox is deleted, files included, after 30 minutes with no request from that visitor. The server keeps at most 50 (`DEMO_SANDBOXES`), at most 5 per IP (`DEMO_SANDBOXES_PER_IP`), and removes the least recently used first. A sandbox that grows past 16 MB stops taking changes.
- The `demo_sbx` cookie tells the server which sandbox is yours: 128 random bits, HttpOnly, SameSite=Lax, Secure over HTTPS. Only the agent routes set it. It is used for the sandbox only: it is not logged, not sent anywhere, and not part of the analytics below. Without it, or after the reset, you see the original library.
- Agent sessions live in memory (30 min) and belong to that cookie, so nobody can confirm or undo another visitor's change. Previews, confirm tokens, caps and undo work as on the device.
- Sandboxes live in one process, so run a single machine (`fly scale count 1`).

**The agent's planner on the demo:** the demo uses the rule-based planner. When it can't do something, and for Ask, it says "I can't do that yet" and explains that an AI model on the server would cost too much for a free demo.

A model planner is built and can be switched on: building with `WITH_LLM=1` downloads a pinned Qwen3-4B-Instruct-2507 GGUF (Apache-2.0, checked by SHA-256), and `DEMO_AGENT_LLM=1` turns it on. The rules still answer whenever the model is loading, busy, too slow (25 s) or wrong, and every change still goes through preview, confirm and undo. It runs on the demo machine, so commands never leave the server.

It's off because it was measured too slow on Fly's shared CPU (shared-cpu-2x, 4 GB): 152 s to load, 0.2 tokens/s, 193 s for one command. It needs a dedicated CPU (performance-2x, about $66/month always on). Benchmark on the real machine before switching it on: `fly ssh console -C "python /app/demo/bench_llm.py"`.

**Privacy:** at runtime the server writes only temp copies of the sqlite file: one shared copy that never changes, and one per live sandbox. There is no access or query log, and per-IP rate limits are kept in memory. Its only outbound requests are the optional visit cards below. A CSP, `no-referrer` and same-origin CORP are set. Credits are at `/credits`.

## Analytics (hosted demo only)

Ported from Transit Planner's visitor tracking. Code: `web/src/visits.ts`, `search/demo/visits.py`. The browser part starts only when `/api/stats` returns a `demo` object, and only the demo server returns one. The local app, iOS, Android and desktop collect nothing.

- **Visit cards:** one per page load, sent 5 s after load or when the visitor leaves, whichever comes first. The title names the exact landing URL without the scheme (host, path and query, scrubbed), such as "👀 New visitor on photos.richardli.dev/?read=photos-case-study". A visitor who leaves within 10 s, before the card went out, gets that same card titled "left after 3s": a bounce is always exactly one card. The browser posts to `/api/track`, and the server adds a human likelihood, the IP and a rough location, then posts to Discord in the background.
- **Leave summary:** a visitor who stays longer than 10 s gets one more short card when they leave, such as "🚪 Left photos.richardli.dev/?read=photos-case-study after 2m 14s", with the time on page, the scroll depth and the human likelihood. It goes out at most once per tab session, on `pagehide` or the tab becoming hidden, whichever comes first (mobile Safari often skips `pagehide`). So switching tabs counts as leaving, and the time is up to that moment. Bots, and tabs that were never on screen, get no leave summary. A visitor who leaves between 5 s and 10 s gets only the visit card.
- **Scroll depth** (`📜 Scrolled` on both cards): the deepest point reached, in px and as a % of the scrollable height, such as "62% of the page (4,100 px)", "a little (120 px)" or "no". Counting starts at the first real wheel, touch, key or pointer press, so scroll restoration and scripted jumps before it don't count. After that, every scroll counts, including the scrollbar and the keyboard.
- **Human likelihood** (0–100, ported from firefighter-hazard): the browser counts real input (mouse, scroll, touch, keys) and automation traces (webdriver flag, 0px window, no plugins). The server scores those together with the request headers. The card lists every rule that fired, such as `+25 mouse moved`. Weights: `score_human` in `search/demo/visits.py`.
- **Rough location:** Fly routes each visitor to its nearest server, and the card names that server's city ("Toronto, Canada area"). It is not a geo-IP lookup. The visitor's own timezone is shown next to their clock.
- **Referral**, checked in this order: `?l` LinkedIn, `?r` Resume, `?t` Twitter/X, `?e` Email, `?g` GitHub, `?c` Cover Letter, then `utm_source`, then an AI-assistant referrer, then the source stored from an earlier visit. A stored source makes the card a "Returning visitor" with a `🔁 Referral` line, since that visit's URL has no `?r`. Tracking params are then removed from the address bar. The app's own params (`q`, `stripes`, `noglass`, and the writeup's `read` and `len`) are never a referral and stay in the address bar. AI landings get teal cards, on the first visit only.
- **AI fetchers** (`ChatGPT-User`, `GPTBot`, `ClaudeBot`, `PerplexityBot`, ...): each fetch writes one `ai_fetch` JSON line to the Fly logs. It names the page as host, path and query, with `q=` removed and numeric ids replaced by `:id`, such as `photos.richardli.dev/?read=photos-case-study`. User-triggered fetches (`*-User`) also post to Discord, with the same page in the title and the `📄 Page` field.
- **What is sent:** event label with the landing URL (host, path and query, scrubbed), device and OS, the full landing URL (scrubbed), referral params and referrer, the visitor's clock and timezone, time on page, scroll depth (px and %), the raw human signals, IP, and the edge region. **Never sent:** search text (`?q=` is removed from every URL), photos or photo IDs (`/photo/123` becomes `/photo/:id`), or agent messages.
- **Skipped:** `localhost`, any browser that once opened a URL with `?m` (stored as `skip_tracking`), and holding `/` while the page loads.

| Env (optional; unset = off) | Used for |
|---|---|
| `DISCORD_WEBHOOK_URL` | Every visit card: AI traffic in teal, everything else in blurple |

Fill in `search/demo/deploy/.env` from `.env.example` (gitignored), then run `fly secrets import -a photos-demo < search/demo/deploy/.env`. Webhook URLs stay on the server.
