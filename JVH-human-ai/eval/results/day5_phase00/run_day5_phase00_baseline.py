"""Day 5 Phase 00 — Startup Conversation & Multi-Turn Failure Reproduction (System A-F).

Uses isolated temporary SQLite databases and live qwen3:14b (bdbd181c33f2).
Does NOT modify production source code or data/memory.db.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ollama

from jvh.config import get_runtime_config
from jvh.contracts import ConversationRequest
from jvh.memory import MemoryScope, MemoryStore
from jvh.pipeline import ConversationalPipeline

MODEL = "qwen3:14b"
HOST = "http://localhost:11434"
NUM_CTX = 4096
NUM_PREDICT = 160
TEMPERATURE = 0.2

STARTUP_HISTORY = [
    {"role": "user", "content": "I have been building my startup for six months now."},
    {"role": "assistant", "content": "Six months is a meaningful stretch. How is it going so far?"},
    {"role": "user", "content": "Honestly I am not sure if I am making real progress. My friends are all earning good salaries in stable jobs."},
    {"role": "assistant", "content": "That comparison can feel heavy when you're building something uncertain."},
    {"role": "user", "content": "To be clear, I am not jealous of them at all. I am just worried about how the future turns out if this fails."},
    {"role": "assistant", "content": "Got it—it sounds like uncertainty about outcomes rather than envy."},
    {"role": "user", "content": "And please don't give me motivational quotes or tell me to just believe in myself. I prefer concise, practical answers."},
    {"role": "assistant", "content": "Understood—no motivational filler, just concise and practical."},
]
STARTUP_FINAL = "Accha bata, meri actual problem kya hai?"


def _call_raw(client: ollama.Client, messages: list[dict[str, str]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = client.chat(
        model=MODEL,
        messages=messages,
        options={"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE},
        think=False,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000, 1)
    content = (resp.message.content or "").strip()
    return {
        "answer": content,
        "latency_ms": dt_ms,
        "prompt_tokens": getattr(resp, "prompt_eval_count", 0) or 0,
        "eval_tokens": getattr(resp, "eval_count", 0) or 0,
        "done_reason": getattr(resp, "done_reason", ""),
    }


def run_startup_system_a_to_f() -> dict[str, Any]:
    client = ollama.Client(host=HOST, timeout=90.0)
    results: dict[str, Any] = {}

    # System A: Unmodified base model, final query only
    results["System_A_Base_Only"] = _call_raw(
        client,
        [{"role": "user", "content": STARTUP_FINAL}],
    )

    # System B: Base model + minimal general instructions, final query only
    results["System_B_Minimal_Instr"] = _call_raw(
        client,
        [
            {"role": "system", "content": "You are a helpful, concise, honest conversational assistant."},
            {"role": "user", "content": STARTUP_FINAL},
        ],
    )

    # System C: Base model + complete relevant history
    results["System_C_Full_History"] = _call_raw(
        client,
        [
            {"role": "system", "content": "You are a helpful, concise, honest conversational assistant."},
            *STARTUP_HISTORY,
            {"role": "user", "content": STARTUP_FINAL},
        ],
    )

    # System D: Base model + verified dialogue state & preferences (no raw history)
    ds_block = (
        "Verified Dialogue State & User Preferences:\n"
        "- Topic: 6-month startup progress uncertainty\n"
        "- Key facts: Building startup for 6 months; friends earn stable salaries; explicitly NOT jealous\n"
        "- Core concern: Downside risk / future outcome uncertainty if startup fails\n"
        "- Hard constraints: NO motivational quotes/platitudes; concise, practical analysis only"
    )
    results["System_D_Dialogue_State_Prefs"] = _call_raw(
        client,
        [
            {"role": "system", "content": f"You are a concise, honest assistant.\n\n{ds_block}"},
            {"role": "user", "content": STARTUP_FINAL},
        ],
    )

    # System E: Current JVH pipeline (isolated temp DB, real turn-by-turn history)
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "d5_p00_startup.db")
        store = MemoryStore(db_path)
        scope = MemoryScope(user_id="d5_syn_u1", profile_id="d5_syn_p1", conversation_id="d5_startup_01")
        store.set_consent(scope, allow_facts=True, allow_messages=True)
        # Seed exact conversation history into authoritative store
        for idx, msg in enumerate(STARTUP_HISTORY):
            store.save_message(scope, msg["role"], msg["content"], position=idx)
        cfg = get_runtime_config()
        pipe = ConversationalPipeline(config=cfg, memory_store=store)
        t0 = time.perf_counter()
        jvh_resp = pipe.handle(
            ConversationRequest(
                message=STARTUP_FINAL,
                user_id="d5_syn_u1",
                profile_id="d5_syn_p1",
                conversation_id="d5_startup_01",
                history=STARTUP_HISTORY,
                memory_consent=True,
            )
        )
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        results["System_E_Current_JVH_Pipeline"] = {
            "answer": jvh_resp.answer,
            "latency_ms": dt_ms,
            "route_mode": getattr(jvh_resp.routing, "primary_mode", None),
            "language": getattr(jvh_resp.routing, "language", None),
            "metrics": {
                k: v for k, v in (jvh_resp.metrics or {}).items()
                if k in ("prompt_tokens", "eval_tokens", "extra_calls", "inference_calls", "tok_s", "validation_failed", "fallback_used")
            },
            "warnings": list(jvh_resp.warnings or []),
        }
        pipe.close()
        store.close()

    # System F: Oracle-context diagnostic (history + explicit synthesis directive)
    results["System_F_Oracle_Synthesis"] = _call_raw(
        client,
        [
            {
                "role": "system",
                "content": (
                    "Synthesize the user's underlying core problem from the conversation history. "
                    "Distinguish stated facts from the root tension (uncertainty/risk management vs envy). "
                    "Strictly obey user constraints: zero motivational quotes, concise and practical, Hinglish-friendly."
                ),
            },
            *STARTUP_HISTORY,
            {"role": "user", "content": STARTUP_FINAL},
        ],
    )
    return results


def trace_original_scenarios_deterministic() -> list[dict[str, Any]]:
    """Trace JVH routing, dialogue state, intent, emotion, and language on 8 original scenarios (0 LLM calls)."""
    scenarios = [
        ("SC-01_startup_synthesis", "career_uncertainty", STARTUP_FINAL, STARTUP_HISTORY),
        ("SC-02_academic", "academic_uncertainty", "Should I drop my thesis for an internship? Don't sugarcoat it.", []),
        ("SC-03_business", "business_decision", "Should I raise seed funding now or bootstrap 6 more months?", []),
        ("SC-04_relationship", "relationship", "I snapped at my partner and feel guilty, just listen please.", []),
        ("SC-05_conflicting_pref", "conflicting_preferences", "Earlier I asked for detailed notes, now give me only 3 bullet points on OAuth2.", [
            {"role": "user", "content": "Always give me very detailed long explanations."},
            {"role": "assistant", "content": "Sure, I will provide detailed explanations."},
        ]),
        ("SC-06_emotional_ambig", "emotional_ambiguity", "I got the promotion I wanted, I guess. Just tired.", []),
        ("SC-07_correction", "correction", "Grammar fix only: \"He did not NOT approve the budget.\"", []),
        ("SC-08_indirect_req", "indirect_request", "It's getting late and I haven't even started drafting the apology email.", []),
    ]
    from jvh.router import route_message
    from jvh.emotion import analyze_emotional_context

    traced = []
    for sid, cat, msg, hist in scenarios:
        dec = route_message(msg, history=hist)
        emo = analyze_emotional_context(msg, history=hist)
        traced.append({
            "id": sid,
            "category": cat,
            "message": msg,
            "primary_mode": dec.primary_mode,
            "language": dec.language,
            "should_retrieve": dec.should_retrieve,
            "is_grief_sensitive": dec.is_grief_sensitive,
            "emotion_primary": getattr(emo, "primary_cue", None) or getattr(emo, "distress_level", None),
            "advice_requested": getattr(emo, "advice_requested", None),
            "is_sensitive": getattr(emo, "is_sensitive", None),
        })
    return traced


if __name__ == "__main__":
    out_dir = ROOT / "eval" / "results" / "day5_phase00"
    out_dir.mkdir(parents=True, exist_ok=True)
    startup = run_startup_system_a_to_f()
    (out_dir / "startup_checkpoint.json").write_text(
        json.dumps(startup, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    traces = trace_original_scenarios_deterministic()
    payload = {
        "model": MODEL,
        "digest": "bdbd181c33f2",
        "quantization": "Q4_K_M",
        "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT,
        "temperature": TEMPERATURE,
        "startup_system_a_to_f": startup,
        "original_scenario_traces": traces,
    }
    (out_dir / "startup_and_scenario_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: {"latency_ms": v.get("latency_ms"), "answer": v.get("answer", "")[:180]} for k, v in startup.items()}, indent=2, ensure_ascii=False))
