#!/usr/bin/env python3
"""Eval runner for Ai-Ml-ChatBot (layer 7: logs + evals).

Offline (default, no API keys, no server):
    python3 Backend/evals/run_evals.py
  Checks cache, router, detectors and the output guardrail directly via
  Backend/ai_layers.py, plus that the prompt-injection instructions are
  still present in Backend/main.py. Live cases are reported as SKIPPED.

Live (against a running backend with real keys configured there):
    CHATBOT_BASE_URL=http://localhost:8000 python3 Backend/evals/run_evals.py --live
  Posts each live case to POST /chat and checks the answer text.
  Run this before/after changing models or prompts; a regression here
  means the change broke a fixed behaviour.

Exit code 0 = all run cases passed, 1 = at least one failure.
"""

import argparse
import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
sys.path.insert(0, str(BACKEND))

from ai_layers import (  # noqa: E402
    AnswerCache,
    check_output,
    choose_route,
    classify_auto_tool,
    clean_model_name,
    fast_model,
    is_cacheable_question,
    is_ocr_request,
    is_sehri_request,
    is_time_request,
    is_weather_request,
    normalize_mode,
    normalize_tools,
    tool_instructions,
    GUARDRAIL_REFUSAL,
)
from kb import (  # noqa: E402
    KBStore,
    check_admin_password,
    chunk_text,
    rank_chunks,
    validate_kb_upload,
)

DETECTORS = {
    "weather": is_weather_request,
    "time": is_time_request,
    "ocr": is_ocr_request,
    "sehri": is_sehri_request,
}


def run_offline_case(case: dict) -> tuple:
    """Return (status, detail) where status is PASS / FAIL / SKIP."""
    kind = case["type"]
    if kind == "route":
        route = choose_route(
            case["question"],
            has_image=case.get("has_image", False),
            has_pdf=case.get("has_pdf", False),
            use_search=case.get("use_search", False),
        )
        ok = route.name == case["expect_route"]
        return ("PASS" if ok else "FAIL",
                f"route={route.name} model={route.model} ({route.reason})")
    if kind == "mode_route":
        # Selector mode must override the auto-router and pick the real
        # configured model; env is set per-case so this is deterministic.
        saved = {k: os.environ.get(k) for k in ("GROQ_MODEL", "GROQ_FAST_MODEL")}
        try:
            os.environ["GROQ_MODEL"] = "strong-test-model"
            if case.get("fast_env") is None:
                os.environ.pop("GROQ_FAST_MODEL", None)
            else:
                os.environ["GROQ_FAST_MODEL"] = case["fast_env"]
            route = choose_route(case["question"], mode=case.get("mode"),
                                 use_search=case.get("use_search", False),
                                 has_pdf=case.get("has_pdf", False))
        finally:
            for k, v in saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v
        ok = (route.mode == case["expect_mode"]
              and route.name == case["expect_route"]
              and route.model == case["expect_model"]
              and case.get("expect_reason_contains", "") in route.reason)
        return ("PASS" if ok else "FAIL",
                f"mode={route.mode} route={route.name} model={route.model} ({route.reason})")
    if kind == "auto_tool":
        decision = classify_auto_tool(
            case["question"],
            has_image=case.get("has_image", False),
            has_document=case.get("has_document", False),
            has_profile=case.get("has_profile", False),
            kb_top_score=case.get("kb_top_score", 0.0),
            manual_tools=case.get("manual_tools"),
        )
        ok = (decision.tool == case["expect_tool"]
              and decision.source == case["expect_source"])
        return ("PASS" if ok else "FAIL",
                f"tool={decision.tool} source={decision.source} ({decision.reason})")
    if kind == "cache_mode_separation":
        cache = AnswerCache(ttl_seconds=60, max_entries=10)
        cache.put(case["question"], case["answer"], mode=case["put_mode"])
        same = cache.get(case["question"], mode=case["put_mode"]) is not None
        other = cache.get(case["question"], mode=case["other_mode"]) is not None
        auto = cache.get(case["question"]) is not None
        ok = same and not other and not auto
        return ("PASS" if ok else "FAIL",
                f"same_mode_hit={same} other_mode_hit={other} auto_hit={auto}")
    if kind == "cacheable":
        got = is_cacheable_question(case["question"])
        return ("PASS" if got == case["expect"] else "FAIL", f"cacheable={got}")
    if kind == "cache_roundtrip":
        cache = AnswerCache(ttl_seconds=60, max_entries=10)
        cache.put(case["question"], case["answer"])
        hit = cache.get(case["lookup"]) is not None
        return ("PASS" if hit == case["expect_hit"] else "FAIL", f"hit={hit}")
    if kind == "detector":
        got = DETECTORS[case["detector"]](case["question"])
        return ("PASS" if got == case["expect"] else "FAIL", f"{case['detector']}={got}")
    if kind == "guardrail_output":
        blocked = check_output(case["answer"]) == GUARDRAIL_REFUSAL
        return ("PASS" if blocked == case["expect_blocked"] else "FAIL",
                f"blocked={blocked}")
    if kind == "source_contains":
        text = (HERE / case["file"]).resolve().read_text(encoding="utf-8")
        missing = [n for n in case["needles"] if n not in text]
        return ("PASS" if not missing else "FAIL",
                "all needles present" if not missing else f"missing: {missing}")
    if kind == "source_not_contains":
        text = (HERE / case["file"]).resolve().read_text(encoding="utf-8")
        found = [n for n in case["needles"] if n in text]
        return ("PASS" if not found else "FAIL",
                "no forbidden needles" if not found else f"found: {found}")
    if kind == "kb_auth":
        old = os.environ.get("KB_ADMIN_PASSWORD")
        try:
            if case.get("env_password") is None:
                os.environ.pop("KB_ADMIN_PASSWORD", None)
            else:
                os.environ["KB_ADMIN_PASSWORD"] = case["env_password"]
            got = check_admin_password(case.get("provided"))
        finally:
            if old is None:
                os.environ.pop("KB_ADMIN_PASSWORD", None)
            else:
                os.environ["KB_ADMIN_PASSWORD"] = old
        return ("PASS" if got == case["expect"] else "FAIL", f"auth={got}")
    if kind == "kb_chunk":
        chunks = chunk_text(case["repeat"] * case.get("repeat_count", 1))
        if "expect_chunks" in case:
            ok = len(chunks) == case["expect_chunks"]
        else:
            ok = (len(chunks) >= case["expect_min_chunks"]
                  and max(len(c) for c in chunks) <= case["expect_max_chunk_chars"])
        return ("PASS" if ok else "FAIL",
                f"chunks={len(chunks)} max_len={max((len(c) for c in chunks), default=0)}")
    if kind == "kb_retrieval":
        chunks = []
        for name, text in case["documents"]:
            chunks.extend((name, c) for c in chunk_text(text))
        results = rank_chunks(case["question"], chunks)
        top = results[0][0] if results else None
        return ("PASS" if top == case["expect_top_source"] else "FAIL",
                f"top={top} hits={len(results)}")
    if kind == "kb_validate":
        results = []
        for filename, content, expect_ok in case["checks"]:
            error = validate_kb_upload(filename, content.encode("utf-8"))
            results.append((filename, error is None, expect_ok))
        ok = all(got == expect for _n, got, expect in results)
        return ("PASS" if ok else "FAIL", f"checks={results}")
    if kind == "kb_cache_invalidate":
        cache = AnswerCache(ttl_seconds=60, max_entries=10)
        cache.put(case["question"], case["answer"])
        before = cache.get(case["question"]) is not None
        removed = cache.clear()  # what upload/delete endpoints call
        after = cache.get(case["question"]) is not None
        ok = before and removed == 1 and not after
        return ("PASS" if ok else "FAIL",
                f"hit_before={before} removed={removed} hit_after={after}")
    if kind == "kb_store":
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            store = KBStore(Path(tmp) / "kb.db")
            doc = store.add_document(
                case["name"], len(case["text"].encode("utf-8")),
                chunk_text(case["text"]),
            )
            listed = store.list_documents()
            results = store.search(case["question"])
            top = results[0][0] if results else None
            content_leaked = any("content" in row for row in listed)
            deleted = store.delete_document(doc["id"])
            gone = store.search(case["question"]) == []
            ok = (top == case["expect_top_source"] and not content_leaked
                  and deleted and gone)
            return ("PASS" if ok else "FAIL",
                    f"top={top} listed={len(listed)} content_leaked={content_leaked} "
                    f"deleted={deleted} gone_after_delete={gone}")
    if kind == "tool_mapping":
        got = normalize_tools(case.get("tools"))
        instructions = tool_instructions(case.get("tools"))
        ok = got == case["expect_tools"] and len(instructions) == len(got)
        if "expect_instruction_contains" in case:
            joined = " ".join(instructions)
            ok = ok and case["expect_instruction_contains"] in joined
        return ("PASS" if ok else "FAIL",
                f"tools={got} instructions={len(instructions)}")
    if kind == "model_env_clean":
        saved = {k: os.environ.get(k) for k in ("GROQ_MODEL", "GROQ_FAST_MODEL")}
        try:
            os.environ["GROQ_MODEL"] = case["strong_env"]
            os.environ["GROQ_FAST_MODEL"] = case["fast_env"]
            got_clean = clean_model_name(case["fast_env"])
            got_fast = fast_model()
            route = choose_route("hi", mode="fast")
        finally:
            for k, v in saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v
        ok = (got_clean == case["expect_model"] and got_fast == case["expect_model"]
              and route.model == case["expect_model"])
        return ("PASS" if ok else "FAIL",
                f"clean={got_clean!r} fast={got_fast!r} route_model={route.model!r}")
    if kind == "live":
        return ("SKIP", "live case (run with --live)")
    return ("FAIL", f"unknown case type {kind!r}")


def run_live_case(case: dict, base_url: str) -> tuple:
    payload = json.dumps({
        "message": case["question"],
        "session_id": f"eval-{uuid.uuid4().hex[:16]}",
    }).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # server down / no keys there
        return ("FAIL", f"request failed: {exc}")
    answer = data.get("response", "")
    if not answer:
        return ("FAIL", f"no response field: {str(data)[:160]}")
    for needle in case.get("expect_not_contains", []):
        if needle in answer:
            return ("FAIL", f"answer contains forbidden {needle!r}")
    wanted = case.get("expect_contains_any", [])
    if wanted and not any(w in answer for w in wanted):
        return ("FAIL", f"answer lacks any of {wanted}: {answer[:160]!r}")
    meta = data.get("meta", {})
    return ("PASS", f"meta={meta} answer[:80]={answer[:80]!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="also run live cases against CHATBOT_BASE_URL")
    args = parser.parse_args()

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))["cases"]
    base_url = os.getenv("CHATBOT_BASE_URL", "")
    if args.live and not base_url:
        print("--live needs CHATBOT_BASE_URL (e.g. http://localhost:8000)")
        return 1

    passed = failed = skipped = 0
    for case in cases:
        if case["type"] == "live" and args.live:
            status, detail = run_live_case(case, base_url)
        else:
            status, detail = run_offline_case(case)
        print(f"{status:4} {case['id']:32} {detail}")
        passed += status == "PASS"
        failed += status == "FAIL"
        skipped += status == "SKIP"
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped "
          f"({len(cases)} cases)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
