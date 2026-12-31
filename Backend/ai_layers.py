"""AI-system layers for Ai-Ml-ChatBot: cache, model router, output guardrail.

Pure standard library on purpose: Backend/evals/run_evals.py imports this
module offline (no FastAPI, no LangChain, no API keys) to test the layers.

Layers from the 31 Dec 2026 audit (DevMonk 7-layer reel):
  1 system prompt   - in main.py build_context_prompt / build_pdf_prompt
  2 RAG             - in main.py (FAISS)
  3 MCP tools       - intentionally absent: public chatbot, no actions
  4 permission/RBAC - intentionally absent: no private data to protect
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

    def get(self, question: str) -> Optional[str]:
        if not is_cacheable_question(question):
            return None
        now = time.time()
        key = normalize_question(question)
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

    def put(self, question: str, answer: str) -> bool:
        if not is_cacheable_question(question) or not is_cacheable_answer(answer):
            return False
        key = normalize_question(question)
        self._entries[key] = _CacheEntry(
            answer=answer, stored_at=time.time(), tokens=_tokens(key)
        )
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return True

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


@dataclass
class Route:
    name: str          # "fast" | "strong"
    model: str
    reason: str


def strong_model() -> str:
    return os.getenv("GROQ_MODEL", STRONG_MODEL_DEFAULT)


def fast_model() -> str:
    return os.getenv("GROQ_FAST_MODEL", "").strip() or strong_model()


def choose_route(
    message: str,
    *,
    has_image: bool = False,
    has_pdf: bool = False,
    use_search: bool = False,
    rag_context_chars: int = 0,
) -> Route:
    """Pick fast vs strong model for a text question. Pure + testable."""
    if has_image or has_pdf:
        return Route("strong", strong_model(), "image/pdf input")
    if use_search:
        return Route("strong", strong_model(), "web-search synthesis")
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
