"""Phase 24 controlled experiments, ablations, memory-leak, privacy, and live qwen3:14b benchmark.

Usage:
  python3 eval/results/phase24/run_phase24_experiments.py          # deterministic ablations + leak + privacy
  python3 eval/results/phase24/run_phase24_experiments.py --live   # includes bounded live qwen3:14b comparison
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import tracemalloc
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jvh.config import (
    ModelCapabilities,
    RuntimeConfig,
    get_runtime_profile,
    read_host_memory_mb,
)
from jvh.contracts import ConversationRequest
from jvh.memory import DeletionRequest, DeletionScope, MemoryScope, MemoryStore
from jvh.pipeline import ConversationalPipeline


class _DeterministicFakeClient:
    def chat(self, **kwargs: Any) -> Any:
        return type(
            "FakeResp",
            (),
            {
                "message": type("M", (), {"content": "I have noted that for you."})(),
                "done_reason": "stop",
                "prompt_eval_count": 48,
                "eval_count": 10,
                "eval_duration": 8_000_000,
            },
        )()


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return round(s[idx], 3)


def _run_pipeline_workload(cfg: RuntimeConfig, *, warmup: int = 3, measured: int = 24) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        ms = MemoryStore(db_path=os.path.join(tmp, "bench24.db"))
        sc = MemoryScope(user_id="u_b24", profile_id="p_b24", project_id="proj_b24", conversation_id="c_b24")
        ms.set_consent(sc, allow_facts=True, allow_checkpoints=True, allow_messages=True)
        for i in range(25):
            ms.put_fact(sc, subject="user", key=f"fact_{i}", value=f"value_{i}")
        caps = ModelCapabilities(
            model_name=cfg.model_name,
            installed=True,
            digest="bdbd181c33f2",
            parameter_size="14.8B",
            quantization="Q4_K_M",
            context_length=40960,
            supports_thinking=True,
        )
        pipe = ConversationalPipeline(config=cfg, capabilities=caps, memory_store=ms)
        pipe._client = _DeterministicFakeClient()
        try:
            prompts = [
                "Hi!",
                "What is my fact_5?",
                "Explain Python decorators clearly.",
                "What is 25 * 14?",
                "Thanks!",
                "Can you summarize that?",
            ]
            for i in range(warmup):
                pipe.handle(ConversationRequest(
                    message=prompts[i % len(prompts)],
                    user_id=sc.user_id,
                    profile_id=sc.profile_id,
                    project_id=sc.project_id,
                    conversation_id=sc.conversation_id,
                    memory_consent=True,
                ))
            latencies: list[float] = []
            llm_calls = 0
            for i in range(measured):
                t0 = time.perf_counter()
                r = pipe.handle(ConversationRequest(
                    message=prompts[i % len(prompts)],
                    user_id=sc.user_id,
                    profile_id=sc.profile_id,
                    project_id=sc.project_id,
                    conversation_id=sc.conversation_id,
                    memory_consent=True,
                ))
                latencies.append((time.perf_counter() - t0) * 1000.0)
                if r.metrics.get("eval_tokens", 0) > 0 or (
                    not r.metrics.get("deterministic_fast_path") and r.mode not in ("deterministic_tool", "capability_boundary")
                ):
                    llm_calls += 1
            return {
                "profile": cfg.profile_name,
                "deterministic_social_fast_path": cfg.deterministic_social_fast_path,
                "warmup": warmup,
                "measured": measured,
                "median_ms": _percentile(latencies, 0.50),
                "p95_ms": _percentile(latencies, 0.95),
                "min_ms": round(min(latencies), 3),
                "max_ms": round(max(latencies), 3),
                "model_calls_dispatched": llm_calls,
                "sqlite_pool_connections": len(ms._pool_conns),
            }
        finally:
            pipe.close()


def _run_memory_leak_check(cycles: int = 60) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        ms = MemoryStore(db_path=os.path.join(tmp, "leak24.db"))
        sc = MemoryScope(user_id="u_leak", profile_id="p_leak", conversation_id="c_leak")
        ms.set_consent(sc, allow_facts=True, allow_messages=True)
        pipe = ConversationalPipeline(config=get_runtime_profile("BALANCED"), memory_store=ms)
        pipe._client = _DeterministicFakeClient()
        try:
            for i in range(10):
                pipe.handle(ConversationRequest(message=f"Warmup {i}", user_id=sc.user_id, profile_id=sc.profile_id, conversation_id=sc.conversation_id, memory_consent=True))
            gc.collect()
            tracemalloc.start()
            snap_start = tracemalloc.take_snapshot()
            for i in range(cycles):
                pipe.handle(ConversationRequest(message=f"Cycle message {i}", user_id=sc.user_id, profile_id=sc.profile_id, conversation_id=sc.conversation_id, memory_consent=True))
            gc.collect()
            snap_end = tracemalloc.take_snapshot()
            cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            diff_bytes = sum(s.size_diff for s in snap_end.compare_to(snap_start, "lineno"))
            return {
                "cycles": cycles,
                "net_traced_diff_kib": round(diff_bytes / 1024.0, 2),
                "traced_current_kib": round(cur / 1024.0, 2),
                "traced_peak_kib": round(peak / 1024.0, 2),
                "sqlite_pool_connections": len(ms._pool_conns),
                "bounded_growth_ok": abs(diff_bytes) < 512 * 1024,
            }
        finally:
            pipe.close()


def _run_privacy_verification() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        ms = MemoryStore(db_path=os.path.join(tmp, "priv24.db"))
        sc_a = MemoryScope(user_id="alice", profile_id="prof_a", project_id="proj_a", conversation_id="conv_a")
        sc_b = MemoryScope(user_id="bob", profile_id="prof_b", project_id="proj_b", conversation_id="conv_b")
        ms.set_consent(sc_a, allow_facts=True, allow_messages=True)
        ms.set_consent(sc_b, allow_facts=True, allow_messages=True)
        ms.put_fact(sc_a, subject="user", key="secret_token", value="ALICE_SECRET_999")
        pipe = ConversationalPipeline(config=get_runtime_profile("LOW_LATENCY"), memory_store=ms)
        captured: list[Any] = []

        class _CaptureClient:
            def chat(self, **kwargs: Any) -> Any:
                captured.append(kwargs.get("messages", []))
                return _DeterministicFakeClient().chat(**kwargs)

        pipe._client = _CaptureClient()
        try:
            # 1. Cross-profile isolation
            pipe.handle(ConversationRequest(message="What is my secret_token?", user_id="bob", profile_id="prof_b", project_id="proj_b", conversation_id="conv_b", memory_consent=True))
            bob_sees_alice = "ALICE_SECRET_999" in json.dumps(captured[-1])

            # 2. Unauthorized deletion must be denied (fail-closed)
            unauth_res = ms.execute_deletion(DeletionRequest(
                user_id="alice", profile_id="prof_a", scope=DeletionScope.ALL_MEMORIES
            ))
            unauthorized_denied = (not unauth_res.ok) and (unauth_res.status.name == "DENIED")

            # 3. Authorized deletion + zero resurrection check
            auth_res = ms.execute_deletion(DeletionRequest(
                user_id="alice",
                profile_id="prof_a",
                scope=DeletionScope.ALL_MEMORIES,
                confirmed=True,
                authenticated_user_id="alice",
                actor_is_authorized=True,
            ))
            pipe.handle(ConversationRequest(message="What is my secret_token?", user_id="alice", profile_id="prof_a", project_id="proj_a", conversation_id="conv_a", memory_consent=True))
            resurrected_after_delete = "ALICE_SECRET_999" in json.dumps(captured[-1])

            return {
                "cross_profile_leak": bob_sees_alice,
                "unauthorized_deletion_denied": unauthorized_denied,
                "authorized_deletion_ok": auth_res.ok,
                "deleted_memory_resurrection": resurrected_after_delete,
                "privacy_passed": (not bob_sees_alice) and unauthorized_denied and auth_res.ok and (not resurrected_after_delete),
            }
        finally:
            pipe.close()


def _run_live_qwen3_14b_comparison() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        ms = MemoryStore(db_path=os.path.join(tmp, "live24.db"))
        sc = MemoryScope(user_id="u_live", profile_id="p_live", conversation_id="c_live")
        ms.set_consent(sc, allow_facts=True, allow_messages=True)
        # Paired comparison: BALANCED vs LOW_LATENCY on representative workload
        workload = [
            ("greeting", "Hi!"),
            ("casual_tech", "Explain in two short sentences what a Python decorator does."),
            ("hindi", "सफलता के लिए दो छोटे सुझाव हिंदी में लिखो।"),
            ("arithmetic", "What is 145 * 23?"),
            ("acknowledgment", "Thanks!"),
        ]
        results: dict[str, Any] = {}
        for prof_name in ("BALANCED", "LOW_LATENCY"):
            cfg = get_runtime_profile(prof_name)
            pipe = ConversationalPipeline(config=cfg, memory_store=ms)
            turns: list[dict[str, Any]] = []
            for label, msg in workload:
                t0 = time.perf_counter()
                r = pipe.handle(ConversationRequest(
                    message=msg,
                    user_id=sc.user_id,
                    profile_id=sc.profile_id,
                    conversation_id=f"{sc.conversation_id}_{prof_name}",
                ))
                wall_ms = (time.perf_counter() - t0) * 1000.0
                turns.append({
                    "label": label,
                    "mode": r.mode,
                    "wall_ms": round(wall_ms, 2),
                    "prompt_tokens": r.metrics.get("prompt_tokens", 0),
                    "eval_tokens": r.metrics.get("eval_tokens", 0),
                    "tok_s": r.metrics.get("tok_s", 0.0),
                    "fast_path": bool(r.metrics.get("deterministic_fast_path")),
                    "answer_len": len(r.answer),
                })
            # Note: don't close ms between profiles since shared, just close worker
            if getattr(pipe, "background_worker", None) is not None:
                pipe.background_worker.stop()
            lat_list = [t["wall_ms"] for t in turns]
            results[prof_name] = {
                "turns": turns,
                "median_wall_ms": _percentile(lat_list, 0.50),
                "total_wall_ms": round(sum(lat_list), 2),
                "total_prompt_tokens": sum(t["prompt_tokens"] for t in turns),
                "total_eval_tokens": sum(t["eval_tokens"] for t in turns),
                "mem_after": read_host_memory_mb(max_age_s=0.0),
            }
        ms.close()
        return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    out: dict[str, Any] = {
        "phase": "24",
        "workload_type": "deterministic_fake_model_pipeline" + ("_and_live_qwen3_14b" if args.live else ""),
        "host_memory_mb": read_host_memory_mb(max_age_s=0.0),
        "process_max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "experiments": {
            "balanced_pooled": _run_pipeline_workload(get_runtime_profile("BALANCED")),
            "low_memory_pooled": _run_pipeline_workload(get_runtime_profile("LOW_MEMORY")),
            "low_latency_pooled_fast_social": _run_pipeline_workload(get_runtime_profile("LOW_LATENCY")),
            "quality_priority_pooled": _run_pipeline_workload(get_runtime_profile("QUALITY_PRIORITY")),
        },
        "memory_leak_check": _run_memory_leak_check(),
        "privacy_verification": _run_privacy_verification(),
    }
    if args.live:
        out["live_qwen3_14b_comparison"] = _run_live_qwen3_14b_comparison()

    out_path = Path(__file__).resolve().parent / "phase24_experiments.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
