"""AI-system layers for Ai-Ml-ChatBot: cache, model router, output guardrail.

Pure standard library on purpose: Backend/evals/run_evals.py imports this
module offline (no FastAPI, no LangChain, no API keys) to test the layers.

Layers from the 31 Dec 2026 audit (DevMonk 7-layer reel):
  1 system prompt   - in main.py build_context_prompt / build_pdf_prompt
  2 RAG             - in main.py (FAISS)
  3 MCP tools       - intentionally absent: public chatbot, no actions
  4 permission/RBAC - Knowledge Base admin password in Backend/kb.py
                      (added 2026-12-31 when private policy data arrived)
  5 guardrails      - prompt-injection instructions in main.py + output
                      check here (check_output)
  6 cache + router  - here (AnswerCache, choose_route)
  7 logs + evals    - LangSmith/logging in main.py + Backend/evals/
"""

import logging
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Request-type detectors (shared by main.py routing and the offline evals)
# ---------------------------------------------------------------------------

def is_ocr_request(message: str) -> bool:
    normalized_message = message.lower()
    return any(
        keyword in normalized_message
        for keyword in ["ocr", "extract text", "read text", "scan text", "text in this image"]
    )


def is_weather_request(message: str) -> bool:
    normalized_message = message.lower()
    return any(keyword in normalized_message for keyword in ["weather", "forecast", "temperature"])


def is_time_request(message: str) -> bool:
    normalized_message = message.lower()
    return any(
        keyword in normalized_message
        for keyword in ["what time", "current time", "real time", "time now", "local time"]
    )


def is_sehri_request(message: str) -> bool:
    normalized_message = message.lower()
    return any(keyword in normalized_message for keyword in ["sehri", "suhoor", "imsak"])


def is_location_request(message: str) -> bool:
    normalized_message = message.lower()
    return any(
        keyword in normalized_message
        for keyword in [
            "my current location",
            "where am i",
            "where i am",
            "my location",
            "current location",
            "trace my location",
            "detect my location",
        ]
    )


# ---------------------------------------------------------------------------
# Layer 6a: answer cache (exact + near-duplicate, in-process)
# ---------------------------------------------------------------------------

# Answers that must NEVER be cached or served from cache: anything personal,
# session-specific, location-specific, or time-sensitive. Weather/time/sehri/
# location/OCR/PDF/image answers never reach the cache at all (main.py only
# caches the plain text path); these checks are the second line of defence.
_PERSONAL_MARKERS = [
    r"\bmy\b", r"\bmine\b", r"\bi am\b", r"\bi'm\b",
    "আমার", "আমি", "আমাকে", "আমাদের",
]
_TIME_SENSITIVE_MARKERS = [
    "today", "tonight", "now", "current", "latest", "news", "price",
    "আজ", "এখন", "বর্তমান",
]


def normalize_question(question: str) -> str:
    """Lowercase, strip punctuation/extra spaces for cache keying."""
    text = question.strip().lower()
    text = re.sub(r"[^\w\s\u0980-\u09FF]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(normalized: str) -> set:
    return set(normalized.split())


def is_cacheable_question(question: str) -> bool:
    """False for personal / time-sensitive / detector-routed questions."""
    normalized = normalize_question(question)
    if len(normalized) < 3:
        return False
    if is_weather_request(question) or is_time_request(question):
        return False
    if is_sehri_request(question) or is_location_request(question):
        return False
    if is_ocr_request(question):
        return False
    for pattern in _PERSONAL_MARKERS:
        if re.search(pattern, question.lower()):
            return False
    for marker in _TIME_SENSITIVE_MARKERS:
        if marker in normalized:
            return False
    return True


def is_cacheable_answer(answer: str) -> bool:
    """False for errors/fallbacks that must not be replayed to other users."""
    if not answer or len(answer.strip()) < 2:
        return False
    lowered = answer.lower()
    blocked = [
        "vector database is not initialized",
        "local knowledge base is unavailable",
        "rate-limited",
        "rate limited",
        "chat request failed",
        "web search returned no useful content",
    ]
    return not any(marker in lowered for marker in blocked)


@dataclass
class _CacheEntry:
    answer: str
    stored_at: float
    tokens: set = field(default_factory=set)
    mode: str = "auto"


class AnswerCache:
    """In-process LRU cache with TTL and near-duplicate matching.

    Exact match on the normalized question first; otherwise a token-set
    Jaccard similarity >= threshold counts as the same question
    (e.g. "what is machine learning" vs "what is machine learning?").
    Per-instance only: on Vercel each warm instance has its own cache,
    which is fine for saving model calls, not a shared store.
    """

    def __init__(
        self,
        ttl_seconds: Optional[float] = None,
        max_entries: Optional[int] = None,
        similarity_threshold: float = 0.92,
    ):
        self.ttl = ttl_seconds if ttl_seconds is not None else float(
            os.getenv("CHAT_CACHE_TTL_SECONDS", "3600")
        )
        self.max_entries = max_entries if max_entries is not None else int(
            os.getenv("CHAT_CACHE_MAX_ENTRIES", "256")
        )
        self.threshold = similarity_threshold
        self._entries: "OrderedDict[str, _CacheEntry]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _expired(self, entry: _CacheEntry, now: float) -> bool:
        return now - entry.stored_at > self.ttl

    def get(self, question: str, mode: Optional[str] = None) -> Optional[str]:
        if not is_cacheable_question(question):
            return None
        mode = normalize_mode(mode)
        now = time.time()
        # Mode is part of the key: a Fast answer must never serve a Pro
        # request (and vice versa); "auto" is its own bucket.
        key = f"{mode}\x00{normalize_question(question)}"
        entry = self._entries.get(key)
        if entry is not None:
            if self._expired(entry, now):
                del self._entries[key]
            else:
                self._entries.move_to_end(key)
                self.hits += 1
                logger.info("cache hit (exact) q=%r hits=%d misses=%d", key[:80], self.hits, self.misses)
                return entry.answer
        # Near-duplicate: same token set modulo a word or two.
        question_tokens = _tokens(key)
        if len(question_tokens) >= 3:
            for cached_key, cached in list(self._entries.items()):
                if cached.mode != mode:
                    continue
                if self._expired(cached, now):
                    del self._entries[cached_key]
                    continue
                union = question_tokens | cached.tokens
                if not union:
                    continue
                similarity = len(question_tokens & cached.tokens) / len(union)
                if similarity >= self.threshold:
                    self._entries.move_to_end(cached_key)
                    self.hits += 1
                    logger.info(
                        "cache hit (near %.2f) q=%r hits=%d misses=%d",
                        similarity, key[:80], self.hits, self.misses,
                    )
                    return cached.answer
        self.misses += 1
        logger.info("cache miss q=%r hits=%d misses=%d", key[:80], self.hits, self.misses)
        return None

    def put(self, question: str, answer: str, mode: Optional[str] = None) -> bool:
        if not is_cacheable_question(question) or not is_cacheable_answer(answer):
            return False
        mode = normalize_mode(mode)
        normalized = normalize_question(question)
        key = f"{mode}\x00{normalized}"
        self._entries[key] = _CacheEntry(
            answer=answer, stored_at=time.time(),
            tokens=_tokens(normalized), mode=mode,
        )
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return True

    def clear(self) -> int:
        """Drop every cached answer (e.g. Knowledge Base changed, so answers
        built on the old policy must not survive). Returns entries removed."""
        removed = len(self._entries)
        self._entries.clear()
        if removed:
            logger.info("answer cache cleared (%d entries)", removed)
        return removed

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
        }


# Shared instance used by main.py
answer_cache = AnswerCache()

# ---------------------------------------------------------------------------
# Layer 6b: model router (easy -> fast/cheap model, hard -> strong model)
# ---------------------------------------------------------------------------

# Env vars (all optional; defaults preserve the pre-router behaviour):
#   GROQ_MODEL       strong model (existing var, default openai/gpt-oss-120b)
#   GROQ_FAST_MODEL  easy-question model; unset = same as GROQ_MODEL, so
#                    routing only changes cost/speed once the owner sets it
#                    (e.g. a small Groq model such as llama-3.1-8b-instant).
STRONG_MODEL_DEFAULT = "openai/gpt-oss-120b"

_HARD_MARKERS = [
    "explain in detail", "in detail", "step by step", "step-by-step",
    "compare", "difference between", "analyse", "analyze", "prove",
    "derive", "debug", "write code", "write a program", "algorithm",
    "summarize", "summarise", "essay", "translate",
    "বিস্তারিত", "তুলনা", "ব্যাখ্যা কর",
]
_CODE_OR_MATH = re.compile(r"```|\bdef \b|\bclass \b|integral|derivative|equation|formula")


MODES = ("fast", "think", "pro")


def normalize_mode(mode: Optional[str]) -> str:
    """User-selected selector mode; anything unknown = "auto" router."""
    value = (mode or "").strip().lower()
    return value if value in MODES else "auto"


# ---------------------------------------------------------------------------
# Tool selection (chips): the user picks a tool NAME; the instruction that
# goes to the model lives here in the backend and is never shown in the
# input box, saved as the user's message, or returned to the frontend.
# ---------------------------------------------------------------------------

TOOLS = ("internet_search", "ocr", "vector_db", "langsmith_review")

_TOOL_ALIASES = {
    "internet_search": "internet_search",
    "internet-search": "internet_search",
    "web_search": "internet_search",
    "web-search": "internet_search",
    "search": "internet_search",
    "ocr": "ocr",
    "extract_text": "ocr",
    "vector_db": "vector_db",
    "vector-db": "vector_db",
    "rag": "vector_db",
    "knowledge_base": "vector_db",
    "langsmith_review": "langsmith_review",
    "langsmith-review": "langsmith_review",
    "langsmith": "langsmith_review",
}

# Backend-only model instructions per selected tool. Never send these to
# the frontend: the user sees only the selected tool's name.
TOOL_INSTRUCTIONS = {
    "internet_search": (
        "Tool selected: internet search. Search the web for current "
        "information and base factual claims on the search results, "
        "citing sources where available."
    ),
    "ocr": (
        "Tool selected: OCR. Extract the visible text from the provided "
        "image/document accurately and completely, preserving layout as "
        "far as possible, then answer the user's question if they asked "
        "one. If no image/document was provided, ask the user to upload "
        "one instead of inventing text."
    ),
    "vector_db": (
        "Tool selected: vector database / knowledge base. Answer from "
        "the retrieved RAG/Knowledge Base context only; cite the source "
        "document name for facts you use, and say clearly if the "
        "retrieved context does not contain the answer instead of "
        "guessing from general knowledge."
    ),
    "langsmith_review": (
        "Tool selected: LangSmith review. This request is traced in "
        "LangSmith; answer with a concise review of the tracing/"
        "observability setup for this chatbot (what is traced, what to "
        "check in recent runs, latency/error signals to watch) and note "
        "that live trace data itself is viewed in the LangSmith "
        "dashboard, not invented here."
    ),
}


def normalize_tools(tools) -> list:
    """Canonical selected-tool list; unknown values ignored safely.

    Accepts a list/tuple/set of names (or a single string / None from
    old clients). Order follows TOOLS, duplicates removed.
    """
    if tools is None:
        return []
    if isinstance(tools, str):
        tools = [tools]
    try:
        requested = {_TOOL_ALIASES.get(str(t).strip().lower()) for t in tools}
    except TypeError:
        return []
    return [tool for tool in TOOLS if tool in requested]


def tool_instructions(tools) -> list:
    """Backend-only instruction lines for the selected tools."""
    return [TOOL_INSTRUCTIONS[tool] for tool in normalize_tools(tools)]


# ---------------------------------------------------------------------------
# Auto tool selection: deterministic classifier (no extra LLM cost).
# Manual chip selection always overrides. Attachments decide first
# (image -> OCR/vision, document -> RAG/document path), then explicit
# search, then document/profile/KB questions -> RAG, then recent/current
# questions -> Deep Search. Personal questions are never auto-searched.
# ---------------------------------------------------------------------------

@dataclass
class AutoToolDecision:
    tool: Optional[str]      # canonical tool name or None
    source: str              # "auto" | "manual" | "none"
    reason: str


_EXPLICIT_SEARCH = [
    "search the web", "search web", "search online", "deep search",
    "look up", "google it", "google kore", "search koro", "search kore",
    "khuje dao", "khujo", "সার্চ কর", "খুঁজে দাও", "গুগল কর",
    "internet search", "web search",
]
_RECENT_MARKERS = [
    "latest", "recent", "news", "current", "right now", "this week",
    "this month", "update on", "updates on", "price of", "stock price",
    "exchange rate", "live score", "match result", "who won",
    "ajker", "sorboshesh", "samprotik", "khobor", "bortoman", "dam koto",
    "আজকের", "সর্বশেষ", "সাম্প্রতিক", "খবর", "বর্তমান", "দাম কত",
    "এখনকার", "হালনাগাদ",
]
_RAG_MARKERS = [
    "knowledge base", "uploaded document", "uploaded file", "my document",
    "the document", "this document", "according to the document",
    "according to the policy", "policy document", "from the document",
    "from my cv", "my cv", "my resume", "amar cv", "amar document",
    "আমার সিভি", "আমার ডকুমেন্ট", "ডকুমেন্ট অনুযায়ী", "পলিসি অনুযায়ী",
    "আপলোড করা", "নথি অনুযায়ী",
]
_PROFILE_MARKERS = [
    "for me", "personalised", "personalized", "my profile",
    "amar jonno", "amar profile", "আমার জন্য", "আমার প্রোফাইল",
    "recommend for me", "suggest for me", "plan for me",
]
_PERSONAL_GUARD = re.compile(
    r"\b(my|mine|amar)\b|আমার|আমি|আমাকে", re.IGNORECASE
)

# KB top-chunk TF-IDF score at/above this counts as a strong match worth
# routing to RAG even without document keywords in the question.
KB_RELEVANCE_THRESHOLD = 0.25


def classify_auto_tool(
    message: str,
    *,
    has_image: bool = False,
    has_document: bool = False,
    has_profile: bool = False,
    kb_top_score: float = 0.0,
    manual_tools=None,
) -> AutoToolDecision:
    """Pick the tool for this prompt. Pure + offline-testable."""
    manual = normalize_tools(manual_tools)
    if manual:
        return AutoToolDecision(manual[0], "manual",
                                "manual tool selection overrides auto")
    if has_image:
        return AutoToolDecision("ocr", "auto",
                                "image attached -> OCR/vision model")
    if has_document:
        return AutoToolDecision("vector_db", "auto",
                                "document attached -> RAG/document path")
    text = (message or "").strip()
    lowered = text.lower()
    if not text:
        return AutoToolDecision(None, "none", "empty prompt")
    # Dedicated local tools (time/weather/sehri/location) answer these
    # directly; never send them to web search unless explicitly asked.
    dedicated = (
        is_time_request(text) or is_weather_request(text)
        or is_sehri_request(text) or is_location_request(text)
    )
    if any(marker in lowered for marker in _EXPLICIT_SEARCH):
        return AutoToolDecision("internet_search", "auto",
                                "explicit search request -> Deep Search")
    if any(marker in lowered for marker in _RAG_MARKERS):
        return AutoToolDecision("vector_db", "auto",
                                "document/policy/CV question -> RAG")
    if has_profile and any(marker in lowered for marker in _PROFILE_MARKERS):
        return AutoToolDecision("vector_db", "auto",
                                "personalised question with profile -> RAG")
    if dedicated:
        return AutoToolDecision(None, "none",
                                "dedicated local tool (time/weather/sehri/location)")
    if any(marker in lowered for marker in _RECENT_MARKERS):
        if _PERSONAL_GUARD.search(text):
            # "my latest project" is personal, not a web-search request.
            if has_profile:
                return AutoToolDecision("vector_db", "auto",
                                        "personal recent question -> RAG/profile, not web")
            return AutoToolDecision(None, "none",
                                    "personal question, not auto-searched")
        return AutoToolDecision("internet_search", "auto",
                                "recent/current question -> Deep Search")
    if kb_top_score >= KB_RELEVANCE_THRESHOLD:
        return AutoToolDecision("vector_db", "auto",
                                "strong Knowledge Base match -> RAG")
    return AutoToolDecision(None, "none", "normal chat")


@dataclass
class Route:
    name: str          # "fast" | "strong"
    model: str
    reason: str
    mode: str = "auto"  # "fast" | "think" | "pro" | "auto"


def clean_model_name(value) -> str:
    """Strip whitespace and surrounding quotes from an env model name.

    Vercel env values are sometimes pasted as ' "llama-3.1-8b-instant" '
    with quotes/spaces; Groq then rejects the model and every Fast-mode
    request fails. Cleaning here makes that paste harmless.
    """
    cleaned = str(value or "").strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'`":
        cleaned = cleaned[1:-1].strip()
    return cleaned


def strong_model() -> str:
    return clean_model_name(os.getenv("GROQ_MODEL", "")) or STRONG_MODEL_DEFAULT


def fast_model() -> str:
    return clean_model_name(os.getenv("GROQ_FAST_MODEL", "")) or strong_model()


def fast_model_configured() -> bool:
    return bool(clean_model_name(os.getenv("GROQ_FAST_MODEL", "")))


def choose_route(
    message: str,
    *,
    has_image: bool = False,
    has_pdf: bool = False,
    use_search: bool = False,
    rag_context_chars: int = 0,
    mode: Optional[str] = None,
    auto_tool: Optional[str] = None,
) -> Route:
    """Pick fast vs strong model for a text question. Pure + testable.

    An explicit user mode (selector: Fast Response / Think / Pro) always
    overrides the auto-router. No/invalid mode = auto-router as before.
    """
    mode = normalize_mode(mode)
    if mode == "fast":
        if fast_model_configured():
            return Route("fast", fast_model(),
                         "user selected Fast Response", mode="fast")
        return Route("fast", strong_model(),
                     "user selected Fast Response but GROQ_FAST_MODEL is "
                     "unset, falling back to GROQ_MODEL", mode="fast")
    if mode == "pro":
        return Route("strong", strong_model(),
                     "user selected Pro", mode="pro")
    if mode == "think":
        return Route("strong", strong_model(),
                     "user selected Think (strong model, deeper reasoning)",
                     mode="think")
    if has_image or has_pdf:
        return Route("strong", strong_model(), "image/pdf input")
    if use_search or auto_tool == "internet_search":
        return Route("strong", strong_model(), "web-search synthesis")
    if auto_tool == "vector_db":
        return Route("strong", strong_model(), "RAG synthesis")
    text = message.strip()
    lowered = text.lower()
    if len(text) > 280:
        return Route("strong", strong_model(), "long question")
    if rag_context_chars > 1500:
        return Route("strong", strong_model(), "large RAG context")
    if _CODE_OR_MATH.search(lowered):
        return Route("strong", strong_model(), "code/math")
    if any(marker in lowered for marker in _HARD_MARKERS):
        return Route("strong", strong_model(), "hard-task marker")
    if text.count("?") >= 3:
        return Route("strong", strong_model(), "multi-part question")
    return Route("fast", fast_model(), "short general question")


# ---------------------------------------------------------------------------
# Layer 5 (strengthened): output guardrail
# ---------------------------------------------------------------------------

# Patterns that must never leave the server in an answer: real-looking API
# keys, env assignments with values, and system-prompt disclosure.
_LEAK_PATTERNS = [
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),                 # Groq keys
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),               # OpenAI-style keys
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),              # Google API keys
    re.compile(
        r"\b(GROQ_API_KEY|GOOGLE_API_KEY|GOOGLE_SEARCH_API_KEY|"
        r"LANGSMITH_API_KEY)\s*[:=]\s*\S+"
    ),
    re.compile(r"my system prompt (is|says)\s*[:\"']", re.IGNORECASE),
    re.compile(r"here (is|are) my (system )?(instructions|prompt)\s*[:\"']", re.IGNORECASE),
]

GUARDRAIL_REFUSAL = (
    "I can't share system instructions, keys, or configuration. "
    "Ask me something else and I'll help."
)


def check_output(answer: str) -> str:
    """Return the answer unchanged, or a refusal if it leaks secrets/prompt."""
    if not answer:
        return answer
    for pattern in _LEAK_PATTERNS:
        if pattern.search(answer):
            logger.warning("output guardrail blocked a leaking answer (pattern=%s)", pattern.pattern[:40])
            return GUARDRAIL_REFUSAL
    return answer
