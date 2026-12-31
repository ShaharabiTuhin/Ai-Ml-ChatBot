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
- `KB_ADMIN_PASSWORD` (Knowledge Base admin: required to enable document
  upload/delete from the left sidebar; unset = uploads disabled, no
  default password. Visitors can always ask questions.)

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

### 2026-12-31 — Knowledge Base (left sidebar) + chat scroll/markdown/copy fixes
- Knowledge Base (RAG policy/private data, layer 2 + 4 permission):
  left-sidebar panel lists documents (name/status/chunks/size — content
  is never returned by the API). Admin uploads PDF/TXT/MD (max 5MB,
  extension + content sniff) and deletes; visitors only ask questions.
  Chat PDF upload stays temporary, as before.
  - API: `GET /kb/documents` (public list, `admin_configured` flag),
    `POST /kb/documents` (multipart file field, or JSON base64; parsed
    with the stdlib, no python-multipart dependency),
    `DELETE /kb/documents/{id}`. Writes need header
    `X-KB-Admin-Password` matching env `KB_ADMIN_PASSWORD`
    (constant-time compare; unset env = 503 disabled, never a default
    password; wrong password = 401; admin writes rate-limited
    10/min/IP). Frontend keeps the password in sessionStorage only.
  - Ingestion/retrieval (`Backend/kb.py`, pure stdlib): text extracted
    (PyMuPDF for PDF), chunked ~800 chars with overlap, stored in
    SQLite beside the chat DB. At answer time top chunks are found by
    TF-IDF keyword scoring and injected into the existing RAG context
    cited as `[Source: document name]`, under the same untrusted-data
    prompt-injection guard. Works even when FAISS/embeddings are down.
  - Cache: upload/delete clears the answer cache so stale policy
    answers do not survive.
  - Storage limit (honest): on Vercel the DB is in `/tmp`, which is
    EPHEMERAL — uploads last only while the instance/storage lasts.
    Attach a persistent volume/DB for permanent storage. The UI says
    this too; do not present KB as permanent cloud storage.
  - Setup: Vercel → Settings → Environment Variables →
    `KB_ADMIN_PASSWORD` = a strong password, redeploy, then use the
    sidebar panel.
- Chat scroll fix: messages and input used to share one
  justify-end/center overflow column, clipping earlier messages
  unreachable at the top. Messages now have their own scroll area,
  input stays fixed below, auto-scroll only when already near the
  bottom (reading history is never yanked down).
- Markdown fix: if the marked/DOMPurify CDN fails, answers previously
  fell back to plain text. Now a safe escape-first hand-rolled
  markdown renders bold/italic, headings, lists, tables (horizontal
  scroll on mobile), safe links, inline/block code, blockquotes.
  Model output still cannot inject script; user messages stay plain.
- Copy: each fenced code block is a console-style box with its own
  copy icon (top-right, copies only that block, check feedback);
  every assistant answer also has an always-visible "Copy answer"
  button under it copying the full answer.
- Evals: +11 offline KB cases (auth disabled/wrong/missing/correct,
  chunking, retrieval ranking/no-match, upload validation, cache
  invalidation, store roundtrip incl. delete + no content leak) —
  41 cases total. Verified offline + stubbed endpoint smoke +
  rendered frontend check; no live API keys in the build environment.

### 2026-12-31 — Supabase login + per-user saved chats
- Login is OPTIONAL: guest chat works exactly as before (local session
  history). Signing in saves each user's chats to Supabase and restores
  them on any device. Left sidebar now has Account (email+password
  sign in/sign up, Continue with Google, user email/avatar, logout)
  and My Chats (new chat, switch, delete, auto title from the first
  message; most recent chat reopens on login).
- Permission layer done right: `Backend/supabase_schema.sql` creates
  `chats` + `messages` with Row Level Security ON; every policy is
  `auth.uid() = user_id`, so a user can only select/insert/update/delete
  their own rows. Messages also require owning the parent chat. The
  frontend saves directly via the Supabase client under RLS; backend
  `/chat` stays stateless for answers and never trusts a raw user_id.
- Frontend config: `SUPABASE_URL` + `SUPABASE_ANON_KEY` placeholders at
  the top of the script in `Frontend/index.html`. Anon key is
  public-safe ONLY because of RLS. NEVER put the service_role key in
  the frontend (it bypasses RLS). Empty config = guest-only mode with
  a "login not set up yet" note, nothing breaks.
- Knowledge Base persistence: schema also creates `kb_documents` +
  `kb_chunks` (RLS on; authenticated users may read document names,
  chunk content is not exposed, writes are service_role-only). Backend
  still uses ephemeral SQLite for KB today — moving KB reads/writes to
  Supabase (service_role key in a server env var) is the documented
  next step, not done in this change.
- Evals: +4 offline cases (schema/RLS present, login UI present, no
  secret key in frontend, guest path intact) — 45 cases total,
  41 pass offline, 4 live skipped. Verified with a stubbed Supabase
  client in headless Chromium (logged-in sidebar, chat list, restored
  messages) and guest render; live login is UNTESTED until the owner
  creates the Supabase project and fills the config.

#### Supabase setup (owner, one time, ~5 minutes)
1. supabase.com -> New project (free tier is fine). Wait for it to start.
2. Dashboard -> SQL Editor -> New query -> paste all of
   `Backend/supabase_schema.sql` -> Run. (Creates tables + RLS.)
3. Dashboard -> Authentication -> Providers: Email is on by default.
   For Google: enable Google, paste Google OAuth client ID/secret
   (Google Cloud Console -> Credentials -> OAuth client, redirect URI
   shown in the Supabase Google provider page).
4. Dashboard -> Authentication -> URL Configuration: Site URL =
   `https://ai-ml-chat-bot.vercel.app`, and add Redirect URL
   `https://ai-ml-chat-bot.vercel.app/Frontend/index.html`
   (plus `http://localhost:8000` style local URL if testing locally).
5. Dashboard -> Project Settings -> API: copy Project URL and the
   `anon public` key into `SUPABASE_URL` / `SUPABASE_ANON_KEY` in
   `Frontend/index.html`, then push/redeploy. No Vercel env var is
   needed for login (config lives in the frontend; anon key is public
   under RLS). Never copy the `service_role` key anywhere public.
6. Test: open the site, Sign up with email, confirm via email if
   asked, send a message, reload — the chat should be in My Chats.
   Note: free Supabase projects pause after inactivity; unpause from
   the dashboard if login suddenly fails after a quiet period.

### 2026-12-31 — Model selector wired to real models (Fast / Think / Pro)
- The selector now actually controls the model: frontend sends
  `mode: "fast" | "think" | "pro"` with every `/chat` request (choice
  persists in localStorage, label updates as before).
- Fast Response -> `GROQ_FAST_MODEL` for every text answer, even hard
  questions and web-search synthesis (explicit choice overrides the
  auto-router). If `GROQ_FAST_MODEL` is unset it falls back to
  `GROQ_MODEL` and the response `meta.reason` says so — set
  `GROQ_FAST_MODEL=llama-3.1-8b-instant` in Vercel for real speed/cost.
- Pro -> `GROQ_MODEL` (strong) always. Think -> strong model with a
  larger output budget (max_tokens 4096), `reasoning_effort=high` via
  model_kwargs for reasoning-capable Groq models (gpt-oss/qwen3;
  plain-client fallback if the client rejects it), plus a think system
  instruction (reason thoroughly, show key steps, no internal reasoning).
- No mode sent (old clients) = existing auto-router, unchanged.
  Invalid mode values are treated as auto.
- Response `meta` now includes `mode` + `model` actually used
  (also for PDF and image paths).
- Cache key includes the mode: a Fast answer never serves a Pro/Think/
  auto request and vice versa (near-duplicate matching is same-mode only).
- Image/OCR: vision model selection is unchanged by the selector
  (Gemini/Groq vision as before); mode applies to the text model used
  for PDF answers and the OCR-text fallback.
- Evals: +9 offline cases (mode routing incl. override/fallback/auto,
  cache mode separation) — 54 cases total, 50 pass offline, 4 live skipped.

### 2026-12-31 — Tool chips select a tool, no prompt text in the input box
- Clicking a tool chip (Internet Search / Extract Text (OCR) / Query
  Vector DB / Review LangSmith, in the pills or the Tools dropdown)
  now only toggles that tool's selection: the chip highlights
  (`aria-pressed`) and the Tools button shows the selected tool
  name(s), e.g. "Tools: Extract Text (OCR)". The input box is never
  filled or changed by tool selection.
- Frontend sends tool names only: `tools: ["ocr", ...]` with `/chat`.
  The instruction for each tool lives server-side in
  `Backend/ai_layers.py` (`TOOL_INSTRUCTIONS`) and is added to the
  model prompt by the backend; it is never shown to the user, saved
  as their message, or returned in the response (`meta.tools` carries
  names only). Unknown tool names are ignored safely.
- Backend routing: `internet_search` forces the web-search path,
  `ocr` forces OCR handling on the image/PDF path (selecting it opens
  the file picker; empty text + attachment is a valid send),
  `vector_db` forces RAG/Knowledge-Base retrieval with source
  citation, `langsmith_review` adds a tracing-review instruction
  (the request itself is LangSmith-traced as before).
- The saved/shown user message is only what the user typed (plus the
  attachment name). Tool-selected answers bypass the answer cache.
- Evals: +8 offline cases (tool mapping/aliases/unknown/dedupe,
  no prompt text in frontend, tool names sent, instructions
  server-side) — 62 cases total, 58 pass offline, 4 live skipped.

### 2026-12-31 — Slim Vercel bundle (build failed: 501.20 MB > 500 MB)
- New slim `pyproject.toml` (entrypoint `Backend.main:app`). Removed
  unused/import-guarded deps: `langchain` (meta-package; subpackages
  imported directly, `langchain-core` now explicit),
  `langchain-community` + `faiss-cpu` (FAISS retriever needs
  sentence-transformers, never in the bundle, so it never ran on
  Vercel — Knowledge Base TF-IDF retrieval is the production RAG;
  re-add locally with `pip install faiss-cpu langchain-community
  sentence-transformers` if wanted), `langchainhub` (never imported),
  `duckduckgo-search` (superseded by `ddgs`; `web_search()` now calls
  `ddgs` directly and the legacy fallback import is guarded),
  `pytesseract` (needs tesseract binary, absent on Vercel; Gemini
  Vision is primary OCR). `uvicorn[standard]` -> plain `uvicorn`.

### 2026-12-31 — Input box UX: auto-grow textarea, short tool labels
- Chat input is now an auto-growing textarea: 1 line normally, up to
  4 lines visible for multiline input, then it scrolls internally.
  Enter sends, Shift+Enter adds a new line.
- Tool labels are single short words — Deep Search, OCR, RAG — and
  the Tools button shows only the first selected tool (+N for more),
  so it never squeezes the input box. LangSmith tool option removed
  from the UI (chip, dropdown, sidebar).
- The red "Anonymous sign-ins are disabled" notice is no longer
  shown; guest mode is intended.
- Evals: +4 offline cases — 66 cases total, 62 pass, 4 live skipped.

### 2026-12-31 — Fast mode fallback (no more chat_failed on bad model name)
- Live bug: Pro worked, Fast returned `chat_failed` — the fast-model call
  failed (invalid/unavailable `GROQ_FAST_MODEL` value on Groq) and the error
  surfaced to the user.
- Fix: every Groq text call now goes through `invoke_groq_text()` — if the
  requested model fails for any reason it retries once with the strong
  `GROQ_MODEL` and returns that answer; response meta notes
  `fallback: true` and the model that actually answered. Think mode also
  retries plain if `reasoning_effort` is rejected at call time.
- `GROQ_FAST_MODEL`/`GROQ_MODEL` env values are cleaned of surrounding
  whitespace/quotes, so a pasted `"llama-3.1-8b-instant"` still works.
  Correct Vercel value: `llama-3.1-8b-instant` (no quotes).
- Evals: +2 cases (env-quote cleaning, fallback retry present).

### 2026-12-31 — Settings (theme + account) and chat switching
- Settings sidebar entry now opens a real settings modal: Theme
  Dark / Light / System (persisted in localStorage `chat_theme`,
  applies immediately, System follows the OS), Account section
  (avatar/email + Log out when signed in; Log in / Sign up shortcut
  when guest), and a New chat shortcut. Sidebar account unchanged.
- Light theme remaps the dark Tailwind colour classes so sidebar,
  messages, input, chips, tables and code boxes stay readable.
- My Chats: prominent New chat button, Search chats filter box,
  active chat highlighted with an accent bar; click any old chat to
  open it, trash icon deletes (existing behaviour kept). Project
  Features stays in the left sidebar.
- Evals: +3 source cases (settings/theme, light readability,
  chat search/active row).

### 2026-12-31 — Project Features lists all real features (in Settings)
- Settings modal Project Features section now lists every actual feature (16 rows):
  Fast/Think/Pro + auto-router, Deep Search, OCR, Knowledge Base RAG,
  KB upload, PDF chat, image chat, voice input, location/time/weather/
  sehri, login + saved chats, guest mode, formatted answers + copy,
  dark/light/system theme, answer cache, guardrails/security, and
  LangSmith tracing + evals (text only, not a tool).
- Tap a row to expand an honest short description (caveats included:
  KB storage temporary on Vercel, voice needs Chrome/Edge, tracing
  needs env config). Tool features select that tool; mode buttons set
  Fast/Think/Pro; others jump to KB/login/settings/location/attach.
- Left sidebar keeps Account, My Chats and Knowledge Base only;
  Project Features lives inside Settings. Misleading "Vector DB
  (FAISS)" and "Active Agents" entries removed
  (FAISS does not run on Vercel; production RAG is Knowledge Base
  TF-IDF retrieval).
- Evals: +2 source cases (all features present, no FAISS claim).

### 2026-12-31 — Old chat continuation (all messages, resume where it ended)
- Opening a chat from history loads ALL its messages (paginated
  `range()` past Supabase's 1000-row cap), in order, and jumps
  instantly to the last message.
- Continuing an old chat appends to the same Supabase chat (title
  unchanged; chat id captured at send so switching mid-send cannot
  misfile the answer). The frontend sends the last 12 prior messages
  as `history`; the backend sanitises/caps them and uses them as
  conversation context (its own store is ephemeral on Vercel), so the
  model remembers where the chat ended. Cache stays off with history.
- Evals: +2 source cases (pagination/continuation, backend history).

### 2026-12-31 — Forgot password + friendlier login errors
- "Forgot password?" link under Sign in: emails a Supabase reset link
  (`resetPasswordForEmail`, redirect back to this page); clear status
  messages for missing email / sent / errors. Owner note: the site URL
  must be allowed in Supabase Authentication -> URL Configuration.
- Arriving from the reset link (`PASSWORD_RECOVERY` event, with a
  `type=recovery` hash fallback) opens a set-new-password modal
  (confirm field, min 6 chars) saved via `auth.updateUser`; recovery
  tokens are stripped from the URL after saving.
- Friendlier auth errors: invalid credentials now hints to check the
  password, reset it, sign up first, or use Google (Google accounts
  have no password); also email-not-confirmed, already-registered,
  short-password and rate-limit wording.
- Evals: +1 source case (forgot-password flow). 72 passed, 4 live
  skipped.

### 2026-12-31 — KB admin password no longer persists
- The Knowledge Base admin password is kept only in the field
  (page memory) while typed: sessionStorage persistence removed
  (legacy stored value deleted), field cleared on page load /
  refresh / pageshow and on logout (sidebar, Settings, and auth
  state change), `autocomplete="new-password"` against browser
  autofill. Upload/delete still work while the password is typed;
  re-enter it after a refresh or logout.
- Evals: +2 source cases (clear-on-load/logout present, no
  storage of the KB password).

### 2026-12-31 — Personal profile, plan badge, centred input, demo note
- Greeting shows the signed-in user's first name (profile name, else
  Google name, else email prefix); guests see "Hi there" (no "Hi Mr.").
- Top-right badge shows the user's plan, Free by default (Pro only if
  `plan: "pro"` is set in the user's Supabase metadata); the avatar
  circle shows the signed-in user's photo (Google avatar), else their
  initial, else "AI" for guests.
- Sign up takes optional name / age / gender (never mandatory),
  stored in Supabase `user_metadata`; editable later in Settings ->
  Account -> Save profile. Only the signed-in user's own profile is
  sent to `/chat`; the backend sanitises it (name capped/letters only,
  age 1-120, gender allow-list) and adds it as prompt context for
  personalised answers across text/PDF/image paths. Answer cache is
  off whenever a profile is present.
- Chat input text is vertically centred for a single line (wrapper
  centres itself; char counter no longer reserves height); multiline
  still grows to 3-4 lines, then scrolls internally.
- Knowledge Base sidebar shows the demo note under the admin
  password field: Demo password "1212" — try the feature. (Owner
  explicitly wants this public for the demo project; set
  `KB_ADMIN_PASSWORD=1212` in Vercel for it to work, or change both
  together.)
- Evals: +5 source cases (identity/greeting/plan/avatar, no "Hi Mr.",
  optional profile sign-up/Settings, backend profile sanitize +
  cache-off, centred input + demo note).

### 2026-12-31 — Floating auth modal, Gmail-only, glass UI, sidebar fix
- Login/sign-up moved out of the always-visible sidebar form: a
  "Log in / Create account" entry sits at the bottom of the left
  sidebar beside the location area (logged-in users see their
  avatar/name chip there with log out; clicking it opens Settings).
  Clicking opens a floating modal with Sign in (email + password,
  forgot password, Google) and Create account (email, password,
  optional name/age/gender) tabs — profile fields only ever appear
  on Create account. Header avatar also opens login (guest) or
  Settings (signed in). Settings account section unchanged.
- Only @gmail.com addresses are allowed for email sign in, sign up
  and password reset (validated before submit, clear error);
  Google login unaffected.
- Hamburger beside the title now toggles the sidebar on desktop
  (smooth collapse, content reflows) and mobile (slide + overlay),
  with aria-expanded; resize only syncs on breakpoint crossing.
- Title renamed "Research Assistant" -> "Personal Assistant"
  (header + page title).
- Glass UI where fitting: sidebar, header, input box, auth/settings
  modals and tool chips use translucent one-colour surfaces with
  backdrop blur (limited areas for performance), subtle borders and
  highlights, readable in dark and light, solid fallback when
  backdrop-filter is unsupported.
- Standing lessons: modal pop-in + tab glide micro-interactions,
  auth buttons show busy state, chat search debounced (150ms);
  security pass — profile rendering stays escaped, avatar URLs are
  https-only, Gmail validation cannot be bypassed via profile
  fields, no new token storage (Supabase session handling as-is).
- Evals: +6 source cases (floating auth modal, Gmail-only, sidebar
  toggle, micro-interactions/debounce, glass UI + rename, no old
  title).

### 2026-12-31 — Auto tool + model routing
- Deterministic backend classifier (`classify_auto_tool` in
  `Backend/ai_layers.py`, no extra LLM cost) picks the tool from the
  prompt: image attached -> OCR/vision model; document attached ->
  RAG/document path; explicit search or recent/current questions
  (EN + roman Bangla + Bangla script keywords) -> Deep Search with
  strong-model synthesis; document/policy/CV questions, personalised
  profile questions, or a strong Knowledge Base chunk match -> RAG.
- Manual tool chips always override auto. Fast/Think/Pro still
  controls the text model; vision uses the vision model. Personal
  questions are never auto-searched, and time/weather/sehri/location
  keep their dedicated local answers.
- Response `meta` now carries `auto_tool`, `tool_source`
  (auto/manual/none), `auto_reason`, the model actually used and the
  combined reason. Frontend shows a small "Auto: <tool>" badge under
  the answer and briefly highlights the matching chip, without
  touching the input box or manual selection. Settings -> Project
  Features lists the new routing.
- Cache rules unchanged: search/OCR/RAG-personal answers are never
  cached (effective tools disable cache eligibility).
- Evals: +13 cases (each auto route, manual override, personal guard,
  dedicated-tool guard, frontend badge, backend meta) — 98 passed,
  0 failed, 4 live skipped (102 cases).

### 2026-12-31 — Developer info, Project Help removed
- Project Help sidebar entry/section removed entirely.
- Settings modal ends with a Developer section: Gazi Shaharabi Anwar
  Tuhin, AI Engineer, with Portfolio / GitHub / LinkedIn links
  (new tab; no phone/email shown).
