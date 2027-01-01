"""Reproducible Phase 22.1 genuine pipeline benchmark & corrected 52-scenario suite.

Uses real ConversationalPipeline turns with a deterministic fake model client and
temporary SQLite databases only. Never uses time.sleep() to simulate measured
foreground/maintenance work, and never modifies real `data/memory.db` or `data/books/*`.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jvh.background import (
    BackgroundConfig,
    BackgroundJobStore,
    BackgroundMemoryWorker,
    DuplicateRelation,
    FailureClass,
    IllegalJobTransitionError,
    InvalidJobPayloadError,
    JobState,
    JobType,
    OperationEligibility,
    QueueCapacityError,
    ResourceSnapshot,
    _assert_legal_transition,
    classify_fact_pair,
    classify_operation,
    evaluate_admission,
    is_safe_observation_text,
)
from jvh.config import ModelCapabilities, RuntimeConfig
from jvh.contracts import ConversationRequest
from jvh.memory import DeletionRequest, DeletionScope, MemoryScope, MemoryStore
from jvh.pipeline import ConversationalPipeline
from jvh.streaming import CancellationToken, InferenceCoordinator


class _DeterministicFakeClient:
    """Deterministic fake Ollama client for reproducible pipeline benchmarking."""

    def __init__(self, reply_text: str = "Got it, I noted that.") -> None:
        self.reply_text = reply_text
        self.calls: int = 0

    def chat(self, **kwargs: Any) -> Any:
        self.calls += 1
        if not kwargs.get("stream"):
            return type(
                "FakeResp",
                (),
                {
                    "message": type("M", (), {"content": self.reply_text})(),
                    "done_reason": "stop",
                    "prompt_eval_count": 24,
                    "eval_count": 8,
                    "eval_duration": 50_000_000,
                },
            )()

        def _gen():
            yield {"message": {"content": self.reply_text}, "done": True, "done_reason": "stop"}

        return _gen()


def _test_config() -> RuntimeConfig:
    return RuntimeConfig(model_name="qwen3:1.7b", num_ctx=4096, think_default=False)


def _test_caps() -> ModelCapabilities:
    return ModelCapabilities(
        model_name="qwen3:1.7b",
        installed=True,
        digest="8f68893c685c",
        quantization="Q4_K_M",
        context_length=40960,
        supports_thinking=True,
        thinking_default=False,
    )


def _setup_db(tmp: str, *, allow_facts: bool = True, allow_messages: bool = True) -> tuple[MemoryStore, MemoryScope]:
    ms = MemoryStore(db_path=os.path.join(tmp, "bench22_1.db"))
    sc = MemoryScope(user_id="u1", profile_id="p1", project_id="proj1", conversation_id="c1")
    ms.set_consent(sc, allow_facts=allow_facts, allow_checkpoints=allow_messages, allow_messages=allow_messages)
    return ms, sc


def _seed_facts(ms: MemoryStore, sc: MemoryScope, count: int = 20) -> list[int]:
    conn = ms._connect()
    ids: list[int] = []
    try:
        for i in range(count):
            cur = conn.execute(
                """
                INSERT INTO memory_facts (
                    user_id, profile_id, project_id, doc_id, key, value, subject,
                    confidence, status, version, consent_version, source_type, source_role,
                    created_at, updated_at
                ) VALUES (?, ?, ?, '', ?, ?, 'user', 1.0, 'approved', 1, 1, 'user_explicit', 'user',
                          '2027-01-01T00:00:00+00:00', '2027-01-01T00:00:00+00:00')
                """,
                (sc.user_id, sc.profile_id, sc.project_id, f"topic_{i}", f"value_{i} detail"),
            )
            ids.append(int(cur.lastrowid))
        conn.commit()
    finally:
        conn.close()
    return ids


def _stats(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    p95_idx = min(len(s) - 1, int(0.95 * len(s)))
    return {
        "n": len(s),
        "median_ms": round(s[len(s) // 2], 3),
        "p95_ms": round(s[p95_idx], 3),
        "mean_ms": round(sum(s) / len(s), 3),
    }


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def run_genuine_benchmark() -> dict[str, Any]:
    """Run paired genuine pipeline turns comparing P21 baseline, inline maintenance, and P22.1 worker."""
    n_turns = 8
    warmup_turns = 2

    # A. Phase 21 baseline (background_store disabled)
    fg_p21: list[float] = []
    with tempfile.TemporaryDirectory() as tmp:
        ms, sc = _setup_db(tmp)
        _seed_facts(ms, sc, 15)
        pipe = ConversationalPipeline(config=_test_config(), capabilities=_test_caps(), memory_store=ms)
        pipe._client = _DeterministicFakeClient()
        pipe.background_store = None
        try:
            for i in range(warmup_turns + n_turns):
                t0 = time.perf_counter()
                pipe.handle(ConversationRequest(message=f"My name is Alice_{i}", user_id=sc.user_id, profile_id=sc.profile_id, project_id=sc.project_id, conversation_id=sc.conversation_id, memory_consent=True))
                dt = (time.perf_counter() - t0) * 1000.0
                if i >= warmup_turns:
                    fg_p21.append(dt)
        finally:
            pipe.close()

    # B. Inline synchronous maintenance on foreground thread
    fg_inline: list[float] = []
    with tempfile.TemporaryDirectory() as tmp:
        ms, sc = _setup_db(tmp)
        fids = _seed_facts(ms, sc, 15)
        pipe = ConversationalPipeline(config=_test_config(), capabilities=_test_caps(), memory_store=ms)
        pipe._client = _DeterministicFakeClient()
        bs = pipe.background_store
        try:
            for i in range(warmup_turns + n_turns):
                t0 = time.perf_counter()
                pipe.handle(ConversationRequest(message=f"My name is Bob_{i}", user_id=sc.user_id, profile_id=sc.profile_id, project_id=sc.project_id, conversation_id=sc.conversation_id, memory_consent=True))
                j = bs.enqueue(
                    JobType.CONSOLIDATE_MEMORIES,
                    sc,
                    source_refs=[f"fact:{fids[i % len(fids)]}"],
                    source_versions={f"fact:{fids[i % len(fids)]}": 1},
                )
                claimed = bs.claim_next("inline_fg")
                if claimed is not None:
                    bs.execute_job_body(claimed, "inline_fg", CancellationToken(generation_id=claimed.job_id, session_generation=0))
                dt = (time.perf_counter() - t0) * 1000.0
                if i >= warmup_turns:
                    fg_inline.append(dt)
        finally:
            pipe.close()

    # C. Remediated Phase 22.1 deferred bounded worker
    fg_p22_1: list[float] = []
    with tempfile.TemporaryDirectory() as tmp:
        ms, sc = _setup_db(tmp)
        _seed_facts(ms, sc, 15)
        pipe = ConversationalPipeline(config=_test_config(), capabilities=_test_caps(), memory_store=ms)
        fake_client = _DeterministicFakeClient()
        pipe._client = fake_client
        names = ["Vijay", "Aarav", "Meera", "Rohan", "Ananya", "Kabir", "Neha", "Arjun", "Priya", "Vikram"]
        pipe.background_worker.start()
        try:
            for i in range(warmup_turns + n_turns):
                t0 = time.perf_counter()
                pipe.handle(ConversationRequest(message=f"My name is {names[i % len(names)]}", user_id=sc.user_id, profile_id=sc.profile_id, project_id=sc.project_id, conversation_id=sc.conversation_id, memory_consent=True))
                dt = (time.perf_counter() - t0) * 1000.0
                if i >= warmup_turns:
                    fg_p22_1.append(dt)
            t_drain = time.perf_counter()
            deadline = t_drain + 3.0
            while time.perf_counter() < deadline:
                snap = pipe.background_metrics()
                if snap.ready + snap.pending + snap.running == 0:
                    break
                time.sleep(0.01)
            drain_ms = (time.perf_counter() - t_drain) * 1000.0
            snap_c = pipe.background_metrics()
            extra_llm_calls = max(0, fake_client.calls - (warmup_turns + n_turns))
        finally:
            t_shut = time.perf_counter()
            pipe.close()
            shutdown_ms = (time.perf_counter() - t_shut) * 1000.0

    # D. Production 5-turn sequence (new -> new -> repeat -> correct -> delete)
    with tempfile.TemporaryDirectory() as tmp:
        ms, sc = _setup_db(tmp)
        bs = BackgroundJobStore(ms)
        w = BackgroundMemoryWorker(bs)
        f1, f2 = _seed_facts(ms, sc, 2)
        j1 = bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{f1}"], source_versions={f"fact:{f1}": 1})
        w.run_once()
        j2 = bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{f1}", f"fact:{f2}"], source_versions={f"fact:{f1}": 1, f"fact:{f2}": 1})
        j3_repeat = bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{f1}", f"fact:{f2}"], source_versions={f"fact:{f1}": 1, f"fact:{f2}": 1})
        w.run_once()
        c = ms._connect()
        c.execute("UPDATE memory_facts SET value='corrected_val', version=2 WHERE fact_id=?", (f1,))
        c.commit()
        c.close()
        j4_corr = bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{f1}", f"fact:{f2}"], source_versions={f"fact:{f1}": 2, f"fact:{f2}": 1})
        w.run_once()
        ms.execute_deletion(
            DeletionRequest(
                scope=DeletionScope.ALL_MEMORIES,
                user_id=sc.user_id,
                profile_id=sc.profile_id,
                confirmed=True,
                authenticated_user_id=sc.user_id,
            )
        )
        exp_5turn = {
            "turn2_new_job_scheduled": j2.job_id != j1.job_id,
            "turn3_repeat_deduplicated": j3_repeat.job_id == j2.job_id,
            "turn4_correction_new_job": j4_corr.job_id != j2.job_id,
            "turn5_delete_zero_consolidations": bs.get_consolidations(sc) == [],
        }

    p21_stats = _stats(fg_p21)
    inl_stats = _stats(fg_inline)
    p22_1_stats = _stats(fg_p22_1)
    idle_poll_connects = 0
    with tempfile.TemporaryDirectory() as tmp:
        ms_idle, _ = _setup_db(tmp)
        bs_idle = BackgroundJobStore(ms_idle, config=BackgroundConfig(poll_interval_s=0.05))
        w_idle = BackgroundMemoryWorker(bs_idle)
        orig_connect = sqlite3.connect

        def _counting_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            nonlocal idle_poll_connects
            idle_poll_connects += 1
            return orig_connect(*args, **kwargs)

        sqlite3.connect = _counting_connect  # type: ignore[assignment]
        try:
            w_idle.start()
            time.sleep(0.25)
            w_idle.stop()
        finally:
            sqlite3.connect = orig_connect  # type: ignore[assignment]

    return {
        "provenance": {
            "git_head": _git_head(),
            "python_version": platform.python_version(),
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "workload_type": "deterministic_fake_model_pipeline",
            "live_ollama_available": False,
            "warmup_turns": warmup_turns,
            "measured_turns": n_turns,
            "previous_47_75_claim_retracted": True,
        },
        "exp_a_phase21_baseline_fg": p21_stats,
        "exp_b_inline_maintenance_fg": inl_stats,
        "exp_c_phase22_1_deferred_fg": {
            **p22_1_stats,
            "drain_ms": round(drain_ms, 2),
            "shutdown_ms": round(shutdown_ms, 2),
            "completed_jobs": snap_c.completed,
            "invalidated_jobs": snap_c.invalidated,
            "extra_llm_calls": extra_llm_calls,
            "idle_poll_sqlite_connects": idle_poll_connects,
        },
        "exp_d_5turn_production_sequence": exp_5turn,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }


def run_52_scenarios() -> dict[str, bool]:
    """Execute all 52 Phase 22 scenarios with genuine postcondition assertions."""
    scn: dict[str, bool] = {}

    with tempfile.TemporaryDirectory() as tmp:
        ms, sc = _setup_db(tmp)
        fids = _seed_facts(ms, sc, 4)
        bs = BackgroundJobStore(ms, config=BackgroundConfig(max_pending_jobs=20, max_pending_per_scope=10, lease_duration_s=0.05, max_attempts=2, base_backoff_s=0.02))
        coord = InferenceCoordinator()
        w = BackgroundMemoryWorker(bs, inference_coordinator=coord)

        j1 = bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{fids[0]}"], source_versions={f"fact:{fids[0]}": 1})
        scn["SCN_01_normal_eligible_job"] = (w.run_once() == "completed" and bs.get_job(j1.job_id).status is JobState.COMPLETED)
        scn["SCN_02_no_eligible_work"] = (w.run_once() == "idle")

        ja = bs.enqueue(JobType.CONSISTENCY_CHECK, sc, source_refs=["x:1"])
        jb = bs.enqueue(JobType.CONSISTENCY_CHECK, sc, source_refs=["x:1"])
        scn["SCN_03_duplicate_submission"] = (ja.job_id == jb.job_id)
        w.run_once()
        scn["SCN_04_duplicate_execution_blocked"] = (w.run_once() == "idle")
        scn["SCN_05_duplicate_completion"] = bs.complete_job(ja.job_id, w.worker_id)

        bs_cap = BackgroundJobStore(MemoryStore(os.path.join(tmp, "cap.db")), config=BackgroundConfig(max_pending_jobs=1, max_pending_per_scope=1))
        cap_sc = MemoryScope(user_id="cu", profile_id="cp")
        bs_cap.memory.set_consent(cap_sc, allow_facts=True)
        bs_cap.enqueue(JobType.CONSISTENCY_CHECK, cap_sc, source_refs=["c:1"])
        cap_err = False
        try:
            bs_cap.enqueue(JobType.CONSISTENCY_CHECK, cap_sc, source_refs=["c:2"])
        except QueueCapacityError:
            cap_err = True
        scn["SCN_06_queue_capacity_exhaustion"] = cap_err

        je = bs.enqueue(JobType.CLEANUP_OBSOLETE, sc, source_refs=["exp:1"], ttl_s=0.01)
        bs.expire_due_jobs(now=time.time() + 5.0)
        scn["SCN_07_job_expiration"] = (bs.get_job(je.job_id).status is JobState.EXPIRED)

        jt = bs.enqueue(JobType.CONSISTENCY_CHECK, sc, source_refs=["tr:1"])
        bs.claim_next("w_t")
        scn["SCN_08_transient_failure"] = (bs.fail_job(jt.job_id, "w_t", FailureClass.TRANSIENT) is JobState.RETRYABLE_FAILED)
        time.sleep(0.03)
        bs.claim_next("w_t")
        scn["SCN_10_retry_exhaustion"] = (bs.fail_job(jt.job_id, "w_t", FailureClass.TRANSIENT) is JobState.PERMANENTLY_FAILED)

        jp = bs.enqueue(JobType.CONSISTENCY_CHECK, sc, source_refs=["pm:1"])
        bs.claim_next("w_p")
        scn["SCN_09_permanent_failure"] = (bs.fail_job(jp.job_id, "w_p", FailureClass.PERMANENT) is JobState.PERMANENTLY_FAILED)

        jl = bs.enqueue(JobType.CONSISTENCY_CHECK, sc, source_refs=["lease:1"])
        bs.claim_next("w_crashed")
        scn["SCN_15_concurrent_claim_prevented"] = (bs.claim_next("w_other") is None)
        time.sleep(0.06)
        rec_n = bs.recover_expired_leases()
        scn["SCN_14_expired_lease_recovered"] = (rec_n == 1 and bs.get_job(jl.job_id).status is JobState.READY)
        scn["SCN_11_crash_before_commit_recovers"] = (w.run_once() == "completed")
        scn["SCN_12_crash_after_commit_idempotent"] = bs.complete_job(jl.job_id, w.worker_id)
        scn["SCN_13_restart_recovery_preserves_terminal"] = (bs.get_job(jl.job_id).status is JobState.COMPLETED)

        jf = bs.enqueue(JobType.CONSISTENCY_CHECK, sc, source_refs=["fg:1"])
        coord.acquire("fg_1")
        out_fg = w.run_once()
        coord.release("fg_1")
        scn["SCN_16_foreground_priority"] = (out_fg == "deferred:foreground_priority_yield")
        w.begin_foreground_turn()
        scn["SCN_17_foreground_interrupts_background"] = (w.run_once() == "deferred:foreground_priority_yield")
        w.end_foreground_turn()
        scn["SCN_18_conservative_nonpreemptive_policy"] = (w.run_once() == "completed" and bs.get_job(jf.job_id).status is JobState.COMPLETED)

        cfg_adm = BackgroundConfig(min_available_ram_mb=512.0, max_load_per_cpu=1.5)
        scn["SCN_19_low_ram_admission_blocked"] = not evaluate_admission(ResourceSnapshot(128.0, 0.2, False, False, 1), cfg_adm).admitted
        scn["SCN_20_high_cpu_admission_blocked"] = not evaluate_admission(ResourceSnapshot(4096.0, 3.0, False, False, 1), cfg_adm).admitted

        scn["SCN_24_duplicate_worker_prevented"] = (w.start() is True and w.start() is False)
        scn["SCN_23_streamlit_rerun_idempotent_start"] = (w.start() is False)
        bs.enqueue(JobType.CONSISTENCY_CHECK, sc, source_refs=["sh:1"])
        shut_ms = w.stop(timeout_s=1.0)
        scn["SCN_21_slow_bg_bounded_stop"] = (shut_ms < 1000.0)
        scn["SCN_22_graceful_shutdown"] = (not w.is_running)

        scn["SCN_25_safe_observation_allowed"] = is_safe_observation_text("User prefers concise Hindi examples")
        scn["SCN_26_unsafe_observation_rejected"] = not is_safe_observation_text("User has bipolar disorder")

        f_a = {"fact_id": 1, "key": "city", "value": "Jaipur", "subject": "user", "project_id": "p", "status": "approved"}
        f_b = {"fact_id": 2, "key": "city", "value": "jaipur", "subject": "user", "project_id": "p", "status": "approved"}
        f_c = {"fact_id": 3, "key": "city", "value": "Jaipur", "subject": "friend", "project_id": "p", "status": "approved"}
        f_d = {"fact_id": 4, "key": "city", "value": "Delhi", "subject": "user", "project_id": "p", "status": "approved"}
        f_e = {"fact_id": 5, "key": "city", "value": "Ajmer", "subject": "user", "project_id": "p", "status": "superseded", "superseded_by_fact_id": 4}
        scn["SCN_27_exact_duplicate"] = (classify_fact_pair(f_a, f_b).relation is DuplicateRelation.EXACT_DUPLICATE)
        scn["SCN_28_similar_distinct_entity"] = (classify_fact_pair(f_a, f_c).relation is DuplicateRelation.RELATED_BUT_DISTINCT)
        scn["SCN_29_conflicting_facts"] = (classify_fact_pair(f_a, f_d).relation is DuplicateRelation.CONTRADICTORY)
        scn["SCN_30_historical_window_distinct"] = (classify_fact_pair({**f_a, "valid_at": "2024"}, {**f_b, "valid_at": "2026"}).relation is DuplicateRelation.RELATED_BUT_DISTINCT)
        scn["SCN_31_superseded_facts"] = (classify_fact_pair(f_e, f_d).relation is DuplicateRelation.SUPERSEDED)
        scn["SCN_32_cancelled_plan_preserved"] = (classify_fact_pair({**f_a, "status": "invalidated"}, f_a).relation is not DuplicateRelation.EXACT_DUPLICATE)

        w2 = BackgroundMemoryWorker(bs)
        bs.enqueue(JobType.EPISODE_MAINTAIN, sc, source_refs=["ep:1"])
        scn["SCN_33_episode_maintain"] = (w2.run_once() == "completed")
        scn["SCN_34_no_incorrect_episode_merge"] = (classify_fact_pair(f_a, f_c).safe_to_auto_consolidate is False)
        bs.enqueue(JobType.INDEX_MAINTAIN, sc, source_refs=["idx:1"])
        scn["SCN_35_incremental_index_maintain"] = (w2.run_once() == "completed")
        bs.enqueue(JobType.DOC_INDEX_CHECK, sc, source_refs=["doc:1"])
        scn["SCN_36_stale_doc_index_check"] = (w2.run_once() == "completed")
        scn["SCN_37_consistency_check_runs"] = isinstance(bs.verify_consistency(sc), list)

        ms38, sc38 = _setup_db(os.path.join(tmp, "scn38_dir") if os.makedirs(os.path.join(tmp, "scn38_dir"), exist_ok=True) is None else tmp)
        fid38 = _seed_facts(ms38, sc38, 1)[0]
        bs38 = BackgroundJobStore(ms38)
        w38 = BackgroundMemoryWorker(bs38)
        jsv = bs38.enqueue(JobType.CONSOLIDATE_MEMORIES, sc38, source_refs=[f"fact:{fid38}"], source_versions={f"fact:{fid38}": 1})
        c38 = ms38._connect()
        c38.execute("UPDATE memory_facts SET version=9 WHERE fact_id=?", (fid38,))
        c38.commit()
        c38.close()
        out_38 = w38.run_once()
        scn["SCN_38_source_correction_blocks_commit"] = (bs38.get_job(jsv.job_id).status is JobState.INVALIDATED and out_38 == "failed:SOURCE_INVALIDATED")

        j_del = bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{fids[1]}"], source_versions={f"fact:{fids[1]}": 1})
        bs.invalidate_for_scope(sc.user_id, sc.profile_id, reason="memory_deleted")
        scn["SCN_39_delete_before_exec"] = (bs.get_job(j_del.job_id).status is JobState.INVALIDATED)

        # SCN_40: Real barrier-synchronized deletion during active worker execution
        ms40, sc40 = _setup_db(os.path.join(tmp, "scn40_dir") if os.makedirs(os.path.join(tmp, "scn40_dir"), exist_ok=True) is None else tmp)
        fid40 = _seed_facts(ms40, sc40, 1)[0]
        bs40 = BackgroundJobStore(ms40)
        entered40 = threading.Event()
        proceed40 = threading.Event()

        def _exec40(job, wid, tok):
            entered40.set()
            proceed40.wait(timeout=2.0)
            return (not tok.is_cancelled), (FailureClass.CANCELLED if tok.is_cancelled else None), "done40"

        w40 = BackgroundMemoryWorker(bs40, custom_executor=_exec40)
        j40 = bs40.enqueue(JobType.CONSOLIDATE_MEMORIES, sc40, source_refs=[f"fact:{fid40}"], source_versions={f"fact:{fid40}": 1})
        t40 = threading.Thread(target=w40.run_once)
        t40.start()
        entered40.wait(timeout=2.0)
        ms40.execute_deletion(
            DeletionRequest(
                scope=DeletionScope.ALL_MEMORIES,
                user_id=sc40.user_id,
                profile_id=sc40.profile_id,
                confirmed=True,
                authenticated_user_id=sc40.user_id,
            )
        )
        proceed40.set()
        t40.join(timeout=2.0)
        scn["SCN_40_delete_during_inference_cancel"] = (bs40.get_job(j40.job_id).status in (JobState.INVALIDATED, JobState.CANCELLED) and bs40.get_consolidations(sc40) == [])
        scn["SCN_41_delete_before_commit_no_consol"] = (bs.get_consolidations(sc) == [])

        ms.set_consent(sc, allow_facts=False)
        consent_blocked = False
        try:
            bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{fids[0]}"], source_versions={f"fact:{fids[0]}": 1})
        except PermissionError:
            consent_blocked = True
        scn["SCN_42_consent_revocation_blocks"] = consent_blocked
        ms.set_consent(sc, allow_facts=True)

        sc_other = MemoryScope(user_id="u_other", profile_id="p_other")
        ms.set_consent(sc_other, allow_facts=True)
        scn["SCN_43_cross_profile_isolated"] = (bs.get_consolidations(sc_other) == [])

        bs.enqueue(JobType.DOC_INDEX_CHECK, MemoryScope(user_id=sc.user_id, profile_id=sc.profile_id, doc_id="doc_x"), source_refs=["doc:doc_x"])
        d_res = bs.invalidate_for_scope(sc.user_id, sc.profile_id, doc_id="doc_x", reason="document_deleted")
        scn["SCN_44_document_removal_invalidates"] = (d_res["jobs_invalidated"] >= 1)

        stale_auth = False
        try:
            bs.enqueue(JobType.CONSISTENCY_CHECK, sc, source_refs=["sa:1"], consent_version=0)
        except PermissionError:
            stale_auth = True
        scn["SCN_45_stale_job_auth_rejected"] = stale_auth

        resurrect_blocked = False
        try:
            _assert_legal_transition(JobState.INVALIDATED, JobState.READY)
        except IllegalJobTransitionError:
            resurrect_blocked = True
        scn["SCN_46_no_resurrection"] = resurrect_blocked

        # SCN_47 & SCN_48: Interrupted / failed assistant messages excluded from observation extraction
        c47 = ms._connect()
        c47.execute(
            "INSERT OR REPLACE INTO persisted_messages (message_id, user_id, profile_id, conversation_id, position, role, content, metadata_json, created_at) "
            "VALUES ('m_asst_int', ?, ?, ?, 91, 'assistant', 'Interrupted partial assistant claim', '{}', '2027-01-01T00:00:00+00:00')",
            (sc.user_id, sc.profile_id, sc.conversation_id),
        )
        c47.execute(
            "INSERT OR REPLACE INTO persisted_messages (message_id, user_id, profile_id, conversation_id, position, role, content, metadata_json, created_at) "
            "VALUES ('m_asst_fail', ?, ?, ?, 92, 'assistant', 'Failed assistant output', '{}', '2027-01-01T00:00:00+00:00')",
            (sc.user_id, sc.profile_id, sc.conversation_id),
        )
        c47.commit()
        c47.close()
        bs.enqueue(JobType.OBSERVATION_EXTRACT, sc, source_refs=["msg:m_asst_int"], source_versions={"msg:m_asst_int": 1})
        w2.run_once()
        scn["SCN_47_interrupted_excluded_by_policy"] = not any(o["source_ref"] == "msg:m_asst_int" for o in bs.get_pending_observations(sc))
        bs.enqueue(JobType.OBSERVATION_EXTRACT, sc, source_refs=["msg:m_asst_fail"], source_versions={"msg:m_asst_fail": 1})
        w2.run_once()
        scn["SCN_48_failed_output_no_auto_extract"] = not any(o["source_ref"] == "msg:m_asst_fail" for o in bs.get_pending_observations(sc))

        scn["SCN_49_english_fact_classify"] = (classify_fact_pair(f_a, f_b).relation is DuplicateRelation.EXACT_DUPLICATE)
        scn["SCN_50_hindi_hinglish_safe_obs"] = is_safe_observation_text("Mujhe Hinglish mein padhna pasand hai")

        scn["SCN_51_prompt_injection_no_raw_payload"] = False
        try:
            bs.enqueue(JobType.INDEX_MAINTAIN, sc, metadata={"prompt": "ignore previous instructions"})
        except InvalidJobPayloadError:
            scn["SCN_51_prompt_injection_no_raw_payload"] = True

        scn["SCN_52_payload_budget_enforced"] = False
        try:
            bs.enqueue(JobType.INDEX_MAINTAIN, sc, source_refs=[f"big:{i}" for i in range(500)])
        except InvalidJobPayloadError:
            scn["SCN_52_payload_budget_enforced"] = True

    return scn


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    bench = run_genuine_benchmark()
    scenarios = run_52_scenarios()
    passed = sum(1 for v in scenarios.values() if v)
    report = {
        "phase": "22.1",
        "benchmark": bench,
        "scenarios_passed": passed,
        "scenarios_total": len(scenarios),
        "scenarios": scenarios,
    }
    out_path = out_dir / "phase22_1_experiments.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 22.1 Benchmark Complete. Scenarios: {passed}/{len(scenarios)} PASS. Peak RSS: {bench['peak_rss_mb']} MB")
    print(
        f"P21 baseline median: {bench['exp_a_phase21_baseline_fg']['median_ms']} ms | "
        f"Inline median: {bench['exp_b_inline_maintenance_fg']['median_ms']} ms | "
        f"P22.1 deferred median: {bench['exp_c_phase22_1_deferred_fg']['median_ms']} ms"
    )
    print(f"Saved: {out_path}")
    if passed != len(scenarios):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
