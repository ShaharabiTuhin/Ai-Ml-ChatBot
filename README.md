# Ai-Ml-ChatBot

FastAPI backend (`Backend/main.py`) + static frontend (`Frontend/index.html`).
Live: https://ai-ml-chat-bot.vercel.app

## Environment variables (Vercel → Settings → Environment Variables)
- `GROQ_API_KEY` (required, text chat) — rotate if ever exposed
- `GOOGLE_API_KEY` (vision/OCR), `GOOGLE_VISION_MODEL` or `GOOGLE_MODEL`
- `GROQ_MODEL`, `GROQ_VISION_MODEL` (optional)
- `GROQ_FAST_MODEL` (optional, router: easy questions; unset = same as
  `GROQ_MODEL`, so set a small/cheap Groq model to actually save cost)
- `CHAT_CACHE_TTL_SECONDS` (optional, default 3600),
  `CHAT_CACHE_MAX_ENTRIES` (optional, default 256)
- `GOOGLE_SEARCH_API_KEY`, `GOOGLE_SEARCH_CSE_ID` (optional web search)
- `ALLOWED_ORIGINS` (optional, comma-separated CORS origins)

Never commit real keys. Every update must include a README edit.

## Changelog
### 2026-12-29 — Security audit fix
- CORS restricted from `*` (+credentials) to known origins, credentials off,
  methods GET/POST only. Set `ALLOWED_ORIGINS` if the frontend domain changes.
- `/chat` per-IP rate limit: 20 requests/minute (per-instance; use a gateway
  or Redis for strict limits).
- Message capped at 4000 chars; `session_id` must match `[A-Za-z0-9-]{8,64}`
  (shared `default-session` removed); history endpoint validates the id.
  Note: history is still readable by anyone who obtains a session UUID —
  add real auth if chat history becomes sensitive.
- Assistant markdown is sanitized with DOMPurify before `innerHTML`
  (previously raw `marked` output — XSS via model/scraped content).
- Web-scrape fetch blocks localhost/private IPs and no longer follows
  redirects (SSRF hardening); internal error details no longer returned.
- Verified: no hard-coded API keys in this source copy; SQL queries are
  parameterized; image (8MB) / PDF (12MB) type+size checks already present.
- Still pending (owner action): rotate `GROQ_API_KEY`; confirm
  `GOOGLE_VISION_MODEL`/`GOOGLE_MODEL` env values in Vercel.

### 2026-12-30 — Reel bundle (micro-interactions / motion / security / performance)
Supersedes `chatbot-security-fix-2026-12-29.zip`. No deploy in this bundle.
- Motion: message fade/slide-in, button press scale + focus-visible ring,
  skeleton shimmer lines while waiting (replaces "Thinking..." pulse),
  send button turns into a spinner (button-to-progress) with double-send
  guard, error/empty shake on the input shell, copy button on assistant
  replies, smooth scroll only when already near the bottom. All animation
  honours `prefers-reduced-motion`.
- Streaming feel: short plain-text/markdown answers reveal progressively
  (each partial render re-sanitized with DOMPurify); code fences, tables
  and answers over 2500 chars render instantly to avoid broken layout.
  True token streaming was skipped — `/chat` returns one JSON response and
  changing that contract risks the OCR/PDF/search flows.
- Empty state already existed (greeting + suggestion pills) — kept, plus
  `role="log"`/`aria-live` on the chat container.
- Performance/CLS: CDN `preconnect`, assistant images `loading="lazy"` +
  `decoding="async"` (DOMPurify hook, links forced `noopener noreferrer`),
  `scrollbar-gutter: stable`, fixed icon sizes, reserved counter height,
  debounced (120ms) input handler for send-ready state + 3500+/4000 counter,
  input `maxlength=4000` matching the backend cap. No search box exists, so
  search debounce does not apply; no local images, so WebP/lazy hero N/A.
- Security: DOMPurify kept with explicit profile and forbidden
  style/form/iframe/object/embed/base + inline handlers; error text is
  escaped; prompt-injection guard added — RAG/web/PDF content is treated as
  untrusted data, not instructions. Backend adds `nosniff`, Referrer-Policy,
  Permissions-Policy (camera off, mic/geolocation self only for voice/location)
  and `Cache-Control: no-store` on `/chat*`; GZip for responses ≥1KB.
  Frame denial deliberately NOT set so portfolio live-preview iframes keep working.
- Skipped as harmful/not applicable here: Redis, load balancer, circuit
  breaker, N+1 fix (single parameterized SQLite queries), Brotli (Vercel
  handles compression), deferring marked/DOMPurify (inline script needs them).
- Untouched: `GOOGLE_VISION_MODEL`/`GOOGLE_MODEL` env reading, OCR/PDF flow,
  CORS, rate limit, session validation.
- Still pending (owner action): rotate `GROQ_API_KEY`; confirm
  `GOOGLE_VISION_MODEL`/`GOOGLE_MODEL` in Vercel; history auth if history
  becomes sensitive.

### 2026-12-31 — AI-system layers: cache + router + evals (+ output guardrail)
Audit vs the 7-layer model (system prompt, RAG, MCP, permission,
guardrails, cache+router, logs+evals): system prompt + FAISS RAG already
present, guardrails/logs partial, MCP/RBAC intentionally NOT added
(public chatbot, no private data or actions to protect). Added the
missing fitting layers in `Backend/ai_layers.py` (pure stdlib):
- Cache (layer 6): in-process LRU + TTL (default 1h, 256 entries),
  exact + near-duplicate (token Jaccard >= 0.92) matching. Only plain
  context-free text questions are cached — never personal, weather/time/
  sehri/location, OCR/PDF/image, web-search, history- or location-
  dependent answers, and never error/fallback text. Per-instance only
  (each warm Vercel instance has its own). Hit/miss logged; `/health`
  shows cache stats; `/chat` response gains a `meta` field
  (`cache`, `route`, `model`, `reason`) — frontend ignores it, unchanged.
- Router (layer 6): short general questions -> `GROQ_FAST_MODEL`
  (unset = `GROQ_MODEL`, i.e. no behaviour change until set); long,
  compare/detail/code/math, multi-part, large-RAG, web-search, PDF and
  image questions -> strong `GROQ_MODEL`. Route + model logged per request.
- Guardrails (layer 5, strengthened): every model answer (text, search,
  PDF, image/OCR) passes an output check that blocks API-key patterns,
  env-var leaks and system-prompt disclosure. Existing prompt-injection
  instructions, rate limit and security headers untouched.
- Evals (layer 7): `Backend/evals/cases.json` (30 cases: routing, cache,
  detectors, guardrail, prompt-injection guard presence, Bangla, live
  RAG/refusal/general) + `Backend/evals/run_evals.py`. Offline, no keys:
  `python3 Backend/evals/run_evals.py` (26 pass, 4 live skipped at
  delivery). Live against a running backend:
  `CHATBOT_BASE_URL=http://localhost:8000 python3 Backend/evals/run_evals.py --live`
  — run before/after model or prompt changes.
- Verified offline only (no API keys in the build environment): py_compile,
  offline evals, stubbed endpoint smoke (cache hit = no model call,
  fast/strong routing, meta + /health stats). Live model behaviour,
  OCR/PDF/search flows not re-tested live; code paths unchanged except
  the added guardrail/cache/router wrapping.
- Still pending (owner action): rotate `GROQ_API_KEY`; set
  `GROQ_FAST_MODEL` in Vercel to make the router save cost; confirm
  `GOOGLE_VISION_MODEL`/`GOOGLE_MODEL`.
