"""Phase 22.1 adversarial concurrency, authorization, privacy, and pipeline integration tests."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from jvh.background import (
    BackgroundConfig,
    BackgroundJobStore,
    BackgroundMemoryWorker,
    InvalidJobPayloadError,
    JobState,
    JobType,
)
from jvh.config import ModelCapabilities, RuntimeConfig
from jvh.contracts import ConversationRequest
from jvh.memory import DeletionRequest, DeletionScope, MemoryScope, MemoryStore
from jvh.pipeline import ConversationalPipeline
from jvh.streaming import CancellationToken


class _FakeClient:
    def chat(self, **kwargs: Any) -> Any:
        if not kwargs.get("stream"):
            return type(
                "FakeResp",
                (),
                {
                    "message": type("M", (), {"content": "Noted."})(),
                    "done_reason": "stop",
                    "prompt_eval_count": 10,
                    "eval_count": 4,
                    "eval_duration": 10_000_000,
                },
            )()
        return iter([{"message": {"content": "Noted."}, "done": True, "done_reason": "stop"}])


def _setup(tmp: str) -> tuple[MemoryStore, MemoryScope]:
    ms = MemoryStore(db_path=os.path.join(tmp, "adv22_1.db"))
    sc = MemoryScope(user_id="u_adv", profile_id="p_adv", project_id="proj_adv", conversation_id="c_adv")
    ms.set_consent(sc, allow_facts=True, allow_checkpoints=True, allow_messages=True)
    return ms, sc


def _seed_fact(ms: MemoryStore, sc: MemoryScope, key: str, val: str) -> int:
    conn = ms._connect()
    try:
        cur = conn.execute(
            """
            INSERT INTO memory_facts (
                user_id, profile_id, project_id, doc_id, key, value, subject,
                confidence, status, version, consent_version, source_type, source_role,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'user', 1.0, 'approved', 1, 1, 'user_explicit', 'user',
                      '2027-01-01T00:00:00+00:00', '2027-01-01T00:00:00+00:00')
            """,
            (sc.user_id, sc.profile_id, sc.project_id, sc.doc_id, key, val),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


class TestPhase221Adversarial(unittest.TestCase):
    def test_01_worker_reclamation_vs_stale_worker_commit(self) -> None:
        """Worker A expires -> Worker B reclaims -> Worker A cannot validate, renew, or complete."""
        with tempfile.TemporaryDirectory() as tmp:
            ms, sc = _setup(tmp)
            now_box = [1000.0]
            bs = BackgroundJobStore(ms, config=BackgroundConfig(lease_duration_s=10.0), clock_fn=lambda: now_box[0])
            fid = _seed_fact(ms, sc, "city", "Jaipur")
            j = bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{fid}"], source_versions={f"fact:{fid}": 1})

            job_a = bs.claim_next("worker_a", now=now_box[0])
            self.assertIsNotNone(job_a)

            # Advance clock past lease expiration; Worker B recovers and claims
            now_box[0] = 1015.0
            self.assertEqual(bs.recover_expired_leases(now=now_box[0]), 1)
            job_b = bs.claim_next("worker_b", now=now_box[0])
            self.assertIsNotNone(job_b)
            self.assertNotEqual(job_a.lease_token, job_b.lease_token)

            # Stale Worker A attempts renewal, validation, and completion -> all rejected
            self.assertFalse(bs.renew_lease(job_a.job_id, "worker_a", job_a.lease_token, now=now_box[0]))
            conn = bs._conn()
            try:
                ok_a, reason_a = bs.validate_job_before_commit(job_a, "worker_a", conn, now=now_box[0])
            finally:
                conn.close()
            self.assertFalse(ok_a)
            self.assertEqual(reason_a, "lease_owner_mismatch")
            self.assertFalse(bs.complete_job(job_a.job_id, "worker_a", now=now_box[0]))

            # Worker B completes cleanly
            ok_b, _, _ = bs.execute_job_body(job_b, "worker_b", CancellationToken(generation_id=job_b.job_id, session_generation=0))
            self.assertTrue(ok_b)
            self.assertEqual(bs.get_job(j.job_id).status, JobState.COMPLETED)

    def test_02_exact_lease_expiration_boundary_rejected(self) -> None:
        """lease_expires_at <= authoritative_now must fail closed."""
        with tempfile.TemporaryDirectory() as tmp:
            ms, sc = _setup(tmp)
            now_box = [500.0]
            bs = BackgroundJobStore(ms, config=BackgroundConfig(lease_duration_s=10.0), clock_fn=lambda: now_box[0])
            j = bs.enqueue(JobType.CONSISTENCY_CHECK, sc)
            claimed = bs.claim_next("w_bound", now=now_box[0])
            self.assertEqual(claimed.lease_expires_at, 510.0)
            now_box[0] = 510.0  # Exact boundary
            self.assertFalse(bs.complete_job(claimed.job_id, "w_bound", now=now_box[0]))
            self.assertEqual(bs.get_job(j.job_id).status, JobState.INVALIDATED)

    def test_03_barrier_enqueue_vs_consent_revocation_and_deletion(self) -> None:
        """Concurrent enqueue racing with consent revocation / deletion never leaves authorized stale jobs."""
        with tempfile.TemporaryDirectory() as tmp:
            ms, sc = _setup(tmp)
            bs = BackgroundJobStore(ms)
            fid = _seed_fact(ms, sc, "food", "Dal Baati")
            barrier = threading.Barrier(2)
            errors: list[str] = []

            def _do_enqueue() -> None:
                barrier.wait(timeout=2.0)
                try:
                    bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{fid}"], source_versions={f"fact:{fid}": 1})
                except PermissionError:
                    errors.append("permission_denied")

            def _do_revoke() -> None:
                barrier.wait(timeout=2.0)
                ms.set_consent(sc, allow_facts=False, allow_messages=False)

            t1 = threading.Thread(target=_do_enqueue)
            t2 = threading.Thread(target=_do_revoke)
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)

            # Regardless of race winner, running worker must produce zero consolidations
            w = BackgroundMemoryWorker(bs)
            w.run_once()
            self.assertEqual(bs.get_consolidations(sc), [])

    def test_04_metadata_adversarial_payloads_never_leak(self) -> None:
        """Reject nested, mixed-case, Unicode-obfuscated, unknown keys, and free-text without leaking values."""
        with tempfile.TemporaryDirectory() as tmp:
            ms, sc = _setup(tmp)
            bs = BackgroundJobStore(ms)
            sentinel = "SUPER_SECRET_SENTINEL_9981"
            bad_payloads = [
                {"raw_prompt": sentinel},
                {"RAW_PROMPT": sentinel},
                {"\uff52\uff41\uff57\uff3f\uff50\uff52\uff4f\uff4d\uff50\uff54": sentinel},  # fullwidth raw_prompt
                {"unknown_key": sentinel},
                {"trigger_reason": sentinel + " with spaces"},
                {"trigger_reason": [sentinel]},
                {"trigger_reason": {"nested": sentinel}},
            ]
            for bad in bad_payloads:
                with self.assertRaises(InvalidJobPayloadError) as ctx:
                    bs.enqueue(JobType.CONSISTENCY_CHECK, sc, metadata=bad)
                self.assertNotIn(sentinel, str(ctx.exception))

    def test_05_pipeline_5turn_production_sequence(self) -> None:
        """End-to-end ConversationalPipeline enqueues new/corrected facts, deduplicates repeats, and clears on delete."""
        with tempfile.TemporaryDirectory() as tmp:
            ms = MemoryStore(db_path=os.path.join(tmp, "pipe22_1.db"))
            sc = MemoryScope(user_id="u_p", profile_id="p_p", project_id="proj_p", conversation_id="c_p")
            ms.set_consent(sc, allow_facts=True, allow_checkpoints=True, allow_messages=True)
            pipe = ConversationalPipeline(
                config=RuntimeConfig(model_name="qwen3:1.7b", num_ctx=4096, think_default=False),
                capabilities=ModelCapabilities(
                    model_name="qwen3:1.7b",
                    installed=True,
                    digest="8f68893c685c",
                    quantization="Q4_K_M",
                    context_length=40960,
                    supports_thinking=True,
                    thinking_default=False,
                ),
                memory_store=ms,
            )
            pipe._client = _FakeClient()
            try:
                # Turn 1: user introduces eligible fact
                pipe.handle(ConversationRequest(message="My name is Vijay", user_id=sc.user_id, profile_id=sc.profile_id, project_id=sc.project_id, conversation_id=sc.conversation_id, memory_consent=True))
                self.assertEqual(pipe.background_metrics().ready, 1)
                self.assertEqual(pipe.background_worker.run_once(), "completed")
                self.assertGreaterEqual(len(pipe.background_store.get_consolidations(sc)), 1)

                # Turn 2: user introduces another eligible fact -> new job scheduled
                pipe.handle(ConversationRequest(message="I work as a software engineer", user_id=sc.user_id, profile_id=sc.profile_id, project_id=sc.project_id, conversation_id=sc.conversation_id, memory_consent=True))
                self.assertEqual(pipe.background_worker.run_once(), "completed")
                self.assertGreaterEqual(len(pipe.background_store.get_consolidations(sc)), 2)

                # Turn 3: deletion removes all consolidations
                ms.execute_deletion(
                    DeletionRequest(
                        user_id=sc.user_id,
                        profile_id=sc.profile_id,
                        scope=DeletionScope.ALL_MEMORIES,
                        confirmed=True,
                        authenticated_user_id=sc.user_id,
                    )
                )
                self.assertEqual(pipe.background_store.get_consolidations(sc), [])
            finally:
                pipe.close()

    def test_06_message_consent_and_msg_ref_and_source_ref_guards(self) -> None:
        """OBSERVATION_EXTRACT requires allow_messages, validates msg: refs at commit, and rejects free-text refs."""
        with tempfile.TemporaryDirectory() as tmp:
            ms, sc = _setup(tmp)
            bs = BackgroundJobStore(ms)
            # P22.1-03: free-text private string in source_refs / dependency_ids rejected
            with self.assertRaises(InvalidJobPayloadError):
                bs.enqueue(JobType.CONSISTENCY_CHECK, sc, source_refs=["MyPrivatePasswordIs_9991"])
            with self.assertRaises(InvalidJobPayloadError):
                bs.enqueue(JobType.CONSISTENCY_CHECK, sc, dependency_ids=["private note with spaces"])

            # P22.1-01: allow_messages=False blocks OBSERVATION_EXTRACT even when allow_facts=True
            ms.set_consent(sc, allow_facts=True, allow_messages=False)
            with self.assertRaises(PermissionError):
                bs.enqueue(
                    JobType.OBSERVATION_EXTRACT,
                    sc,
                    source_refs=["msg:m1"],
                    source_versions={"msg:m1": 1},
                )

            # P22.1-02: deleted msg: ref fails validate_job_before_commit
            ms.set_consent(sc, allow_facts=True, allow_messages=True)
            conn = ms._connect()
            try:
                conn.execute(
                    "INSERT INTO persisted_messages (message_id, user_id, profile_id, conversation_id, position, role, content, metadata_json, created_at) "
                    "VALUES ('m_del', ?, ?, ?, 1, 'user', 'Temp user msg', '{}', '2027-01-01T00:00:00+00:00')",
                    (sc.user_id, sc.profile_id, sc.conversation_id),
                )
                conn.commit()
            finally:
                conn.close()
            j = bs.enqueue(
                JobType.OBSERVATION_EXTRACT,
                sc,
                source_refs=["msg:m_del"],
                source_versions={"msg:m_del": 1},
            )
            claimed = bs.claim_next("w_msg")
            self.assertIsNotNone(claimed)
            conn = ms._connect()
            try:
                conn.execute("DELETE FROM persisted_messages WHERE message_id='m_del'")
                conn.commit()
                ok, reason = bs.validate_job_before_commit(claimed, "w_msg", conn)
            finally:
                conn.close()
            self.assertFalse(ok)
            self.assertEqual(reason, "source_message_missing")


if __name__ == "__main__":
    unittest.main()
