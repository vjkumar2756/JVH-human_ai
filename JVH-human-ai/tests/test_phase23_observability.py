"""Phase 23 tests: local privacy-preserving observability, strict schemas, and transaction safety."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from typing import Any

from jvh.background import (
    BackgroundConfig,
    BackgroundJobStore,
    BackgroundMemoryWorker,
    JobState,
    JobType,
)
from jvh.config import ModelCapabilities, RuntimeConfig
from jvh.contracts import ConversationRequest
from jvh.memory import DeletionRequest, DeletionScope, MemoryScope, MemoryStore
from jvh.observability import (
    SCHEMA_VERSION,
    ObservabilityConfig,
    ObservabilityStore,
    TelemetryEventType,
    TelemetrySchemaError,
    new_trace_id,
    sanitize_error_classification,
    utc_now_iso,
    validate_telemetry_event,
)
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
                    "prompt_eval_count": 12,
                    "eval_count": 5,
                    "eval_duration": 10_000_000,
                },
            )()
        return iter([{"message": {"content": "Noted."}, "done": True, "done_reason": "stop"}])


def _make_pipe(ms: MemoryStore, *, obs: ObservabilityStore | None = None) -> ConversationalPipeline:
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
        observability=obs,
    )
    pipe._client = _FakeClient()
    return pipe


def _valid_turn_event(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event_type": TelemetryEventType.TURN_COMPLETED.value,
        "ts_utc": utc_now_iso(),
        "trace_id": new_trace_id(),
        "model_tag": "qwen3:1.7b",
        "model_digest": "8f68893c685c",
        "model_quantization": "Q4_K_M",
        "config_fingerprint": "cfg_1234567890ab",
        "route": "casual",
        "retrieval_attempted": False,
        "evidence_accepted": False,
        "evidence_status": "not_needed",
        "source_count": 0,
        "token_allocation": 4096,
        "prompt_tokens": 12,
        "eval_tokens": 5,
        "retry_count": 0,
        "reason_code": "stop",
        "truncated": False,
        "latency_ms": 12.5,
        "retrieval_ms": 0.0,
        "rss_mb": 42.1,
        "swap_used_mb": 0.0,
        "measurement_sources": {"latency_ms": "process_measured", "prompt_tokens": "model_reported"},
        "outcome": "completed",
    }
    base.update(overrides)
    return base


class TestPhase23Observability(unittest.TestCase):
    def test_01_disabled_by_default_zero_telemetry(self) -> None:
        """Observability is strictly opt-in; default pipeline emits zero files and zero events."""
        with tempfile.TemporaryDirectory() as tmp:
            ms = MemoryStore(db_path=os.path.join(tmp, "p23_default.db"))
            pipe = _make_pipe(ms)
            try:
                self.assertFalse(pipe.observability.enabled)
                req = ConversationRequest(
                    message="Hello there",
                    user_id="u_def",
                    profile_id="p_def",
                    conversation_id="c_def",
                )
                resp = pipe.handle(req)
                self.assertTrue(resp.answer)
                self.assertEqual(pipe.observability_summary()["total_events"], 0)
                self.assertFalse(pipe.observability.config.log_path.exists())
            finally:
                pipe.close()

    def test_02_strict_schema_rejects_sentinels_nesting_and_bool_int(self) -> None:
        """Task 47: reject unknown keys, NFKC forbidden keys, nesting, free text, and bool-as-int without leaking."""
        sentinel = "SYNTHETIC_SECRET_SENTINEL_2301"
        bad_events = [
            _valid_turn_event(raw_prompt=sentinel),
            _valid_turn_event(**{"\uff52\uff41\uff57\uff3f\uff50\uff52\uff4f\uff4d\uff50\uff54": sentinel}),
            _valid_turn_event(unknown_field=sentinel),
            _valid_turn_event(reason_code=f"{sentinel} with spaces"),
            _valid_turn_event(measurement_sources={"nested": {"deep": sentinel}}),
            _valid_turn_event(prompt_tokens=True),  # bool != int
            _valid_turn_event(latency_ms=float("nan")),
            _valid_turn_event(measurement_sources={f"k{i}": "estimated" for i in range(20)}),
            _valid_turn_event(reason_code="A" * 120),
        ]
        for bad in bad_events:
            with self.assertRaises(TelemetrySchemaError) as ctx:
                validate_telemetry_event(bad)
            self.assertNotIn(sentinel, str(ctx.exception))

        # Safe error classification never leaks exception text
        exc = PermissionError(f"Secret detail: {sentinel}")
        cls_name, reason = sanitize_error_classification(exc)
        self.assertEqual(cls_name, "PermissionError")
        self.assertEqual(reason, "permission_denied")
        self.assertNotIn(sentinel, reason)

    def test_03_document_scope_isolation_and_deletion(self) -> None:
        """Task 44: no doc_id/book_name/private content in telemetry across doc switches or after deletion."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "events.jsonl"
            obs = ObservabilityStore(ObservabilityConfig(enabled=True, log_path=log_path))
            ms = MemoryStore(db_path=os.path.join(tmp, "p23_doc.db"))
            sc = MemoryScope(user_id="u_doc", profile_id="p_doc", project_id="proj_doc", conversation_id="c_doc")
            ms.set_consent(sc, allow_facts=True, allow_checkpoints=True, allow_messages=True)
            pipe = _make_pipe(ms, obs=obs)
            try:
                secret_alpha = "PRIVATE_DOC_ALPHA_TOKEN_7711"
                secret_beta = "PRIVATE_DOC_BETA_TOKEN_8822"
                pipe.handle(
                    ConversationRequest(
                        message=f"Remember {secret_alpha}",
                        user_id=sc.user_id,
                        profile_id=sc.profile_id,
                        project_id=sc.project_id,
                        conversation_id=sc.conversation_id,
                        book_hash="doc_alpha_hash",
                        book_name="Confidential_Alpha.pdf",
                        memory_consent=True,
                    )
                )
                pipe.handle(
                    ConversationRequest(
                        message=f"Remember {secret_beta}",
                        user_id=sc.user_id,
                        profile_id=sc.profile_id,
                        project_id=sc.project_id,
                        conversation_id=sc.conversation_id,
                        book_hash="doc_beta_hash",
                        book_name="Confidential_Beta.pdf",
                        memory_consent=True,
                    )
                )
                ms.execute_deletion(
                    DeletionRequest(
                        user_id=sc.user_id,
                        profile_id=sc.profile_id,
                        doc_id="doc_alpha_hash",
                        scope=DeletionScope.DOCUMENT_STATE,
                        confirmed=True,
                        authenticated_user_id=sc.user_id,
                    )
                )
                raw_log = log_path.read_text(encoding="utf-8")
                summary_str = str(pipe.observability_summary())
                for forbidden in (
                    secret_alpha,
                    secret_beta,
                    "doc_alpha_hash",
                    "doc_beta_hash",
                    "Confidential_Alpha.pdf",
                    "Confidential_Beta.pdf",
                    sc.user_id,
                    sc.profile_id,
                ):
                    self.assertNotIn(forbidden, raw_log)
                    self.assertNotIn(forbidden, summary_str)
            finally:
                pipe.close()

    def test_04_transactional_commit_phases_and_instrumentation_failure_resilience(self) -> None:
        """Task 46: distinguish attempted/rejected/committed and never fail commit if telemetry breaks."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "bg_events.jsonl"
            obs = ObservabilityStore(ObservabilityConfig(enabled=True, log_path=log_path))
            ms = MemoryStore(db_path=os.path.join(tmp, "p23_bg.db"))
            sc = MemoryScope(user_id="u_bg", profile_id="p_bg", project_id="proj_bg", conversation_id="c_bg")
            ms.set_consent(sc, allow_facts=True, allow_messages=True)

            # Seed one fact
            conn = ms._connect()
            try:
                cur = conn.execute(
                    "INSERT INTO memory_facts (user_id, profile_id, project_id, doc_id, key, value, subject, "
                    "confidence, status, version, consent_version, source_type, source_role, created_at, updated_at) "
                    "VALUES (?, ?, ?, '', 'city', 'Jaipur', 'user', 1.0, 'approved', 1, 1, 'user_explicit', 'user', "
                    "'2027-01-01T00:00:00+00:00', '2027-01-01T00:00:00+00:00')",
                    (sc.user_id, sc.profile_id, sc.project_id),
                )
                conn.commit()
                fid = int(cur.lastrowid)
            finally:
                conn.close()

            now_box = [1000.0]
            bs = BackgroundJobStore(ms, config=BackgroundConfig(lease_duration_s=10.0), clock_fn=lambda: now_box[0], observability=obs)

            # 1) Normal commit -> attempted + committed
            j1 = bs.enqueue(JobType.CONSOLIDATE_MEMORIES, sc, source_refs=[f"fact:{fid}"], source_versions={f"fact:{fid}": 1})
            c1 = bs.claim_next("w1", now=now_box[0])
            ok1, _, _ = bs.execute_job_body(c1, "w1", CancellationToken(generation_id=c1.job_id, session_generation=0))
            self.assertTrue(ok1)
            events = obs.read_events()
            phases = [e["commit_phase"] for e in events if e["event_type"] == "background_commit"]
            self.assertEqual(phases, ["attempted", "committed"])

            # 2) Expired lease -> attempted + rejected (never committed)
            j2 = bs.enqueue(JobType.CONSISTENCY_CHECK, sc)
            c2 = bs.claim_next("w2", now=now_box[0])
            now_box[0] = 1020.0
            self.assertFalse(bs.complete_job(c2.job_id, "w2", now=now_box[0]))
            phases2 = [e["commit_phase"] for e in obs.read_events() if e["event_type"] == "background_commit"]
            self.assertEqual(phases2[-2:], ["attempted", "rejected"])

            # 3) Instrumentation failure must NEVER break authoritative commit
            class _BrokenObs(ObservabilityStore):
                def record(self, event: Any, *, raise_on_error: bool = False) -> bool:
                    raise OSError("disk full")

            # Use safe wrapper behavior on real ObservabilityStore when log_path is unwritable
            bad_obs = ObservabilityStore(ObservabilityConfig(enabled=True, log_path=Path(tmp) / "missing_dir" / "\0bad"))
            bs_broken = BackgroundJobStore(ms, clock_fn=lambda: now_box[0], observability=bad_obs)
            j3 = bs_broken.enqueue(JobType.CLEANUP_OBSOLETE, sc)
            c3 = bs_broken.claim_next("w3", now=now_box[0])
            self.assertTrue(bs_broken.complete_job(c3.job_id, "w3", now=now_box[0]))
            self.assertEqual(bs_broken.get_job(j3.job_id).status, JobState.COMPLETED)
            self.assertGreaterEqual(bad_obs.dropped_events, 1)

    def test_05_rotation_and_wipe_controls(self) -> None:
        """Rotation bounds file size and wipe() removes active + rotated telemetry files."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "rot.jsonl"
            obs = ObservabilityStore(
                ObservabilityConfig(enabled=True, log_path=log_path, max_file_bytes=600, max_rotated_files=2)
            )
            for i in range(10):
                self.assertTrue(obs.record(_valid_turn_event(source_count=i)))
            self.assertTrue(log_path.exists())
            self.assertTrue(Path(f"{log_path}.1").exists())
            removed = obs.wipe()
            self.assertGreaterEqual(removed, 2)
            self.assertFalse(log_path.exists())
            self.assertFalse(Path(f"{log_path}.1").exists())
            self.assertEqual(obs.aggregate_summary()["total_events"], 0)

    def test_06_authorization_snapshot_invariant_with_observability_on_and_off(self) -> None:
        """Task 45 & 49: enabling/disabling observability never alters auth snapshots or consent enforcement."""
        for enabled in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                obs = ObservabilityStore(ObservabilityConfig(enabled=enabled, log_path=Path(tmp) / "t.jsonl"))
                ms = MemoryStore(db_path=os.path.join(tmp, "auth.db"))
                sc = MemoryScope(user_id="u_a", profile_id="p_a", project_id="proj_a", conversation_id="c_a")
                ms.set_consent(sc, allow_facts=True, allow_messages=True)
                bs = BackgroundJobStore(ms, observability=obs)
                # Forged future consent_version rejected regardless of observability state
                with self.assertRaises(PermissionError):
                    bs.enqueue(JobType.CONSISTENCY_CHECK, sc, consent_version=99)

    def test_07_cross_profile_diagnostics_and_approved_key_plaintext_blocked(self) -> None:
        """P23-01 & P23-02: scope isolation for diagnostics + strict format checks on approved keys."""
        with tempfile.TemporaryDirectory() as tmp:
            obs = ObservabilityStore(ObservabilityConfig(enabled=True, log_path=Path(tmp) / "iso.jsonl"))
            ms = MemoryStore(db_path=os.path.join(tmp, "iso.db"))
            sc_a = MemoryScope(user_id="alice", profile_id="p_alice", project_id="proj_a", conversation_id="ca")
            sc_b = MemoryScope(user_id="bob", profile_id="p_bob", project_id="proj_b", conversation_id="cb")
            ms.set_consent(sc_a, allow_facts=True, allow_messages=True)
            pipe = _make_pipe(ms, obs=obs)
            try:
                pipe.enqueue_background_maintenance(JobType.CONSISTENCY_CHECK, sc_a)
                pipe.handle(
                    ConversationRequest(
                        message="Hello from Alice",
                        user_id=sc_a.user_id,
                        profile_id=sc_a.profile_id,
                        project_id=sc_a.project_id,
                        conversation_id=sc_a.conversation_id,
                    )
                )
                # Bob's scoped background_metrics sees 0 of Alice's jobs
                m_bob = pipe.background_metrics(scope=sc_b)
                self.assertEqual(m_bob.pending + m_bob.ready, 0)
                m_alice = pipe.background_metrics(scope=sc_a)
                self.assertEqual(m_alice.pending + m_alice.ready, 1)

                # Bob's scoped observability_summary is denied when store contains Alice's events
                with self.assertRaises(PermissionError):
                    pipe.observability_summary(scope=sc_b)
                # Alice's own scoped summary succeeds
                self.assertEqual(pipe.observability_summary(scope=sc_a)["total_events"], 1)
            finally:
                pipe.close()

        # P23-02: credentials, paths, and non-hex trace_ids rejected under approved keys
        for bad in (
            _valid_turn_event(reason_code="sk-SECRET_CRED_908"),
            _valid_turn_event(trace_id="user_alice_secret_123"),
            _valid_turn_event(route="/tmp/secret/file.txt"),
            _valid_turn_event(job_type="not_a_real_job"),
        ):
            with self.assertRaises(TelemetrySchemaError):
                validate_telemetry_event(bad)

    def test_08_ttft_not_stamped_when_stream_callback_fails(self) -> None:
        """P23-03: failing stream_callback never stamps ttft_visible_ms; ttft_model_ms shares turn clock."""
        with tempfile.TemporaryDirectory() as tmp:
            obs = ObservabilityStore(ObservabilityConfig(enabled=True, log_path=Path(tmp) / "ttft.jsonl"))
            ms = MemoryStore(db_path=os.path.join(tmp, "ttft.db"))
            pipe = _make_pipe(ms, obs=obs)
            try:
                def _fail_cb(_ev: Any) -> None:
                    raise RuntimeError("UI disconnected")

                resp = pipe.handle(
                    ConversationRequest(
                        message="Hello stream",
                        user_id="u_s",
                        profile_id="p_s",
                        conversation_id="c_s",
                        stream=True,
                        stream_callback=_fail_cb,
                    )
                )
                self.assertIsNone(resp.metrics.get("ttft_visible_ms"))
                self.assertIsNone(resp.metrics.get("ttft_validated_ms"))
                self.assertIsNotNone(resp.metrics.get("ttft_model_ms"))
            finally:
                pipe.close()


if __name__ == "__main__":
    unittest.main()
