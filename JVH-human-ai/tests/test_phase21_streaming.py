"""Phase 21: Comprehensive tests for response lifecycle, streaming, cancellation, coordination, and continuation."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from jvh.config import ModelCapabilities, RuntimeConfig
from jvh.contracts import ConversationRequest
from jvh.memory import DeletionRequest, DeletionScope, MemoryScope, MemoryStore
from jvh.pipeline import ConversationalPipeline
from jvh.streaming import (
    BoundedStreamBuffer,
    CancellationToken,
    ContinuationManager,
    ContinuationRecord,
    DeliveryTier,
    IllegalLifecycleTransitionError,
    IncrementalUtf8Decoder,
    InferenceCoordinator,
    InterruptionKind,
    ResponseLifecycle,
    ResponseState,
    SessionGenerationCoordinator,
    StreamEvent,
    StreamEventGuard,
    StreamEventType,
    ThinkingTagFilter,
    build_semantic_continuation_prompt,
    classify_interruption,
    deduplicate_continuation_output,
    inspect_structured_output,
    safely_close_interrupted_structure,
    select_delivery_tier,
)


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


class _FakeStreamClient:
    """Deterministic fake Ollama client supporting both stream=True and stream=False."""

    def __init__(self, chunks: list[dict[str, Any]] | None = None, *, delay_s: float = 0.0, error: Exception | None = None) -> None:
        self.chunks = chunks or []
        self.delay_s = delay_s
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.closed_count = 0

    def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not kwargs.get("stream"):
            if self.error is not None:
                raise self.error
            text = "".join((c.get("message") or {}).get("content", "") for c in self.chunks)
            return type(
                "FakeResp",
                (),
                {
                    "message": type("M", (), {"content": text})(),
                    "done_reason": "stop",
                    "prompt_eval_count": 20,
                    "eval_count": 10,
                    "eval_duration": 100_000_000,
                },
            )()

        parent = self

        def _gen():
            try:
                for idx, ch in enumerate(parent.chunks):
                    if parent.delay_s > 0:
                        time.sleep(parent.delay_s)
                    if parent.error is not None and idx == len(parent.chunks) // 2:
                        raise parent.error
                    yield ch
            finally:
                parent.closed_count += 1

        return _gen()


class TestPhase21Streaming(unittest.TestCase):
    def _make_pipe(self, tmpdir: str, client: Any) -> tuple[ConversationalPipeline, MemoryStore]:
        db_path = Path(tmpdir) / "mem.db"
        store = MemoryStore(db_path=db_path)
        pipe = ConversationalPipeline(
            config=_test_config(),
            capabilities=_test_caps(),
            memory_store=store,
        )
        pipe._client = client
        return pipe, store

    def test_01_lifecycle_state_machine_and_idempotent_finalization(self) -> None:
        lc = ResponseLifecycle(
            turn_id="t1",
            response_id="r1",
            generation_id="g1",
            session_generation=1,
            user_id="u1",
            profile_id="p1",
            conversation_id="c1",
        )
        lc.transition(ResponseState.PLANNING)
        lc.transition(ResponseState.READY)
        lc.transition(ResponseState.GENERATING)
        self.assertTrue(lc.finalize_once(ResponseState.COMPLETED, delivered_text="Hello"))
        # Duplicate finalization is a no-op
        self.assertFalse(lc.finalize_once(ResponseState.INTERRUPTED, delivered_text="Other"))
        self.assertEqual(lc.state, ResponseState.COMPLETED)
        self.assertEqual(lc.delivered_text, "Hello")

        # Illegal transitions from terminal states must raise
        with self.assertRaises(IllegalLifecycleTransitionError):
            lc.transition(ResponseState.GENERATING)

        lc_inv = ResponseLifecycle(
            turn_id="t2",
            response_id="r2",
            generation_id="g2",
            session_generation=2,
            user_id="u1",
            profile_id="p1",
            conversation_id="c1",
        )
        lc_inv.transition(ResponseState.INVALIDATED)
        with self.assertRaises(IllegalLifecycleTransitionError):
            lc_inv.transition(ResponseState.COMPLETED)

    def test_02_stream_event_guard_rejects_stale_and_out_of_order(self) -> None:
        guard = StreamEventGuard("t1", "g1", 1)
        ok, _ = guard.accept(StreamEvent("t1", "r1", "g1", 1, 1, StreamEventType.RESPONSE_STARTED))
        self.assertTrue(ok)
        # Duplicate seq
        ok, reason = guard.accept(StreamEvent("t1", "r1", "g1", 1, 1, StreamEventType.TEXT_DELTA, text="a"))
        self.assertFalse(ok)
        self.assertEqual(reason, "duplicate_or_out_of_order_seq")
        # Cross-turn
        ok, reason = guard.accept(StreamEvent("t2", "r1", "g1", 1, 2, StreamEventType.TEXT_DELTA, text="a"))
        self.assertFalse(ok)
        self.assertEqual(reason, "cross_turn_event")
        # Stale generation
        ok, reason = guard.accept(StreamEvent("t1", "r1", "g0", 1, 2, StreamEventType.TEXT_DELTA, text="a"))
        self.assertFalse(ok)
        self.assertEqual(reason, "stale_generation_id")
        # Terminal then post-terminal
        ok, _ = guard.accept(StreamEvent("t1", "r1", "g1", 1, 2, StreamEventType.RESPONSE_COMPLETED))
        self.assertTrue(ok)
        ok, reason = guard.accept(StreamEvent("t1", "r1", "g1", 1, 3, StreamEventType.TEXT_DELTA, text="late"))
        self.assertFalse(ok)
        self.assertEqual(reason, "post_terminal_event")

    def test_03_unicode_byte_boundaries_and_thinking_tag_filter(self) -> None:
        sample = "नमस्ते 🙏 Hello! Hinglish mein baat karte hain."
        raw_bytes = sample.encode("utf-8")
        dec = IncrementalUtf8Decoder()
        out = []
        # Split at 1-byte and 2-byte arbitrary boundaries across multi-byte Devanagari & emoji
        for i in range(0, len(raw_bytes), 2):
            out.append(dec.feed(raw_bytes[i : i + 2]))
        out.append(dec.flush())
        self.assertEqual("".join(out), sample)

        tf = ThinkingTagFilter()
        pieces = ["Hi ", "<thi", "nk>secret internal", " reasoning</thi", "nk>there!"]
        visible = "".join(tf.feed(p) for p in pieces) + tf.flush()
        self.assertEqual(visible, "Hi there!")
        self.assertNotIn("secret", visible)
        self.assertNotIn("<think>", visible)

    def test_04_risk_aware_streaming_tiers(self) -> None:
        self.assertEqual(select_delivery_tier("greeting"), DeliveryTier.TIER_1_DIRECT)
        self.assertEqual(select_delivery_tier("casual"), DeliveryTier.TIER_1_DIRECT)
        self.assertEqual(select_delivery_tier("general_knowledge"), DeliveryTier.TIER_2_BUFFERED)
        self.assertEqual(select_delivery_tier("technical"), DeliveryTier.TIER_2_BUFFERED)
        self.assertEqual(select_delivery_tier("book_question", strict_book=True), DeliveryTier.TIER_3_FULL_VALIDATION)
        self.assertEqual(select_delivery_tier("casual", has_private_memory=True), DeliveryTier.TIER_3_FULL_VALIDATION)
        self.assertEqual(select_delivery_tier("general_knowledge", requires_multihop=True), DeliveryTier.TIER_3_FULL_VALIDATION)
        self.assertEqual(select_delivery_tier("grammar_edit"), DeliveryTier.TIER_3_FULL_VALIDATION)
        self.assertEqual(select_delivery_tier("translation"), DeliveryTier.TIER_3_FULL_VALIDATION)
        self.assertEqual(select_delivery_tier("emotional_grief", is_grief_sensitive=True), DeliveryTier.TIER_3_FULL_VALIDATION)

    def test_05_cancellation_supersession_and_stream_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunks = [
                {"message": {"content": "Hello "}, "done": False},
                {"message": {"content": "my friend "}, "done": False},
                {"message": {"content": "how are you?"}, "done": True, "done_reason": "stop"},
            ]
            client = _FakeStreamClient(chunks, delay_s=0.05)
            pipe, store = self._make_pipe(tmp, client)
            try:
                tok = CancellationToken("gen_cancel", 1)
                seen: list[StreamEvent] = []

                def _cb(ev: StreamEvent) -> None:
                    seen.append(ev)
                    if ev.event_type == StreamEventType.TEXT_DELTA and "Hello" in ev.text:
                        tok.cancel(reason="test_stop")

                req = ConversationRequest(
                    message="Hi",
                    user_id="u1",
                    profile_id="p1",
                    conversation_id="c1",
                    stream=True,
                    cancel_token=tok,
                    stream_callback=_cb,
                )
                resp = pipe.handle(req)
                self.assertEqual(resp.lifecycle_state, "INTERRUPTED")
                self.assertTrue(resp.interrupted)
                self.assertEqual(resp.answer, "Hello")
                self.assertGreaterEqual(client.closed_count, 1)
                # Idempotent cancel
                self.assertFalse(tok.cancel("second_cancel"))
            finally:
                pipe.close()

    def test_06_tier3_prevents_premature_citation_or_injection_exposure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunks = [
                {"message": {"content": "The secret is on [Page 999]."}, "done": True, "done_reason": "stop"},
            ]
            client = _FakeStreamClient(chunks)
            pipe, _store = self._make_pipe(tmp, client)
            pipe._retrieve_fn = lambda bh, q, k: [{"page": 1, "text": "Actual fact on page 1.", "score": 0.9, "dense_score": 0.9, "bm25_score": 6.0}]
            try:
                emitted: list[StreamEvent] = []
                req = ConversationRequest(
                    message="What is on page 1 of this book?",
                    user_id="u1",
                    profile_id="p1",
                    conversation_id="c1",
                    book_hash="book_abc",
                    strict_book=True,
                    stream=True,
                    stream_callback=emitted.append,
                )
                resp = pipe.handle(req)
                self.assertEqual(resp.delivery_tier, DeliveryTier.TIER_3_FULL_VALIDATION.value)
                # Unvalidated [Page 999] must NEVER appear in any emitted stream event
                for ev in emitted:
                    self.assertNotIn("Page 999", ev.text)
            finally:
                pipe.close()

    def test_07_interruption_classification_and_quoted_negative_control(self) -> None:
        self.assertEqual(classify_interruption("Stop.")[0], InterruptionKind.EXPLICIT_CANCEL)
        self.assertEqual(classify_interruption("Ruk jao")[0], InterruptionKind.EXPLICIT_CANCEL)
        self.assertEqual(classify_interruption("Continue")[0], InterruptionKind.CONTINUATION)
        self.assertEqual(classify_interruption("Aage batao")[0], InterruptionKind.CONTINUATION)
        self.assertEqual(
            classify_interruption("Jahan se ruk gaye the wahan se continue karo")[0],
            InterruptionKind.CONTINUATION,
        )
        self.assertEqual(classify_interruption("Leave that. Tell me about Python instead.")[0], InterruptionKind.TOPIC_REPLACEMENT)
        self.assertEqual(classify_interruption("Wait, that's not what I meant.")[0], InterruptionKind.CORRECTION)
        self.assertEqual(
            classify_interruption("Actually, explain it in Hindi.", has_unfinished_response=True)[0],
            InterruptionKind.STYLE_CHANGE,
        )
        # Quoted text must NOT trigger cancellation
        self.assertEqual(classify_interruption('"Stop."')[0], InterruptionKind.NONE)
        self.assertEqual(classify_interruption('The book says "stop and continue"')[0], InterruptionKind.NONE)

    def test_08_continuation_10_item_list_dedup_and_code_preservation(self) -> None:
        rec = ContinuationRecord(
            response_id="resp_1",
            original_request="List 10 Python tips",
            delivered_text="1. Use virtualenvs.\n2. Write type hints.\n3. Use context managers.",
            mode="technical",
            requested_language="english",
            completed_numbers=[1, 2, 3],
            target_total=10,
            truncated=True,
        )
        prompt = build_semantic_continuation_prompt(rec)
        self.assertIn("4", prompt)
        self.assertIn("1, 2, 3", prompt)

        dup_candidate = "2. Write type hints.\n3. Use context managers.\n4. Use pathlib.\n5. Write unit tests."
        cleaned, stats = deduplicate_continuation_output(rec, dup_candidate)
        self.assertNotIn("2. Write type hints.", cleaned)
        self.assertIn("4. Use pathlib.", cleaned)
        self.assertGreater(stats["trimmed_overlap_chars"] + stats["removed_items"], 0)

        # Non-adjacent numbered item repetition
        non_adj_cleaned, non_adj_stats = deduplicate_continuation_output(
            rec, "1. Use virtualenvs.\n4. Use pathlib."
        )
        self.assertNotIn("1. Use virtualenvs.", non_adj_cleaned)
        self.assertEqual(non_adj_stats["removed_items"], 1)

        # Code blocks must not have repeated lines stripped
        code_rec = ContinuationRecord(response_id="r2", original_request="Write code", delivered_text="```python\nx = 1\n")
        code_cand = "```python\nx = 1\nx = 1\n```"
        cleaned_code, _ = deduplicate_continuation_output(code_rec, code_cand)
        self.assertEqual(cleaned_code.count("x = 1"), 2)

        # Interrupted structured output detection & safe closing
        st_info = inspect_structured_output("```python\ndef foo():\n    return 1")
        self.assertTrue(st_info["unclosed_code_fence"])
        closed = safely_close_interrupted_structure("```python\ndef foo():\n    return 1")
        self.assertTrue(closed.endswith("```"))
        json_info = inspect_structured_output('{"a": [1, 2')
        self.assertTrue(json_info["unclosed_json"])

    def test_09_partial_persistence_restart_recovery_and_privacy_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(db_path=Path(tmp) / "mem.db")
            scope = MemoryScope(user_id="u1", profile_id="p1", conversation_id="c1")
            store.set_consent(scope, allow_facts=True, allow_checkpoints=True, allow_messages=True)
            fv = store.get_max_deletion_fence("u1", "p1")
            _, cv = store.authorize_channel(scope, "allow_messages", request_permission=True)

            # Cancelled response must NOT persist
            res_cancel = store.save_response_record(
                scope,
                "Secret partial",
                position=1,
                response_metadata={"response_id": "r_c", "completion_status": "cancelled"},
                expected_fence_version=fv,
                expected_consent_version=int(cv),
            )
            self.assertFalse(res_cancel.ok)

            # Interrupted response persists idempotently
            meta = {
                "response_id": "r_int",
                "turn_id": "t1",
                "completion_status": "interrupted",
                "interrupted": True,
                "finalization_status": "finalized",
            }
            r1 = store.save_response_record(
                scope,
                "Partial eligible answer",
                position=1,
                response_metadata=meta,
                expected_fence_version=fv,
                expected_consent_version=int(cv),
            )
            self.assertTrue(r1.ok)
            r2 = store.save_response_record(
                scope,
                "Partial eligible answer",
                position=1,
                response_metadata=meta,
                expected_fence_version=fv,
                expected_consent_version=int(cv),
            )
            self.assertEqual(r2.status, "duplicate_noop")

            rec = store.recover_incomplete_responses(scope)
            self.assertEqual(len(rec), 1)
            self.assertEqual(rec[0]["content"], "Partial eligible answer")

            # Conversation deletion cascades and prevents recovery
            store.execute_deletion(
                DeletionRequest(
                    user_id="u1",
                    profile_id="p1",
                    scope=DeletionScope.CONVERSATION,
                    conversation_id="c1",
                    confirmed=True,
                    authenticated_user_id="u1",
                )
            )
            self.assertEqual(store.recover_incomplete_responses(scope), [])

    def test_10_backpressure_and_inference_coordinator(self) -> None:
        buf = BoundedStreamBuffer(max_pending_events=2, max_buffered_bytes=64)
        e1 = StreamEvent("t", "r", "g", 1, 1, StreamEventType.TEXT_DELTA, text="a" * 30)
        e2 = StreamEvent("t", "r", "g", 1, 2, StreamEventType.TEXT_DELTA, text="b" * 30)
        e3 = StreamEvent("t", "r", "g", 1, 3, StreamEventType.TEXT_DELTA, text="c" * 30)
        self.assertTrue(buf.put(e1))
        self.assertTrue(buf.put(e2))
        # Third event blocks and times out on slow consumer without unbounded growth
        self.assertFalse(buf.put(e3, timeout_s=0.05))
        self.assertLessEqual(buf.high_water_events, 2)
        self.assertLessEqual(buf.high_water_bytes, 64)
        buf.close()

        coord = InferenceCoordinator(acquire_timeout_s=0.1)
        self.assertTrue(coord.acquire("g1"))
        tok = CancellationToken("g2", 2)
        tok.cancel("pre_cancelled")
        self.assertFalse(coord.acquire("g2", tok))
        coord.release("g1")
        self.assertIsNone(coord.active_generation_id)

    def test_11_pipeline_stream_handle_and_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            err_client = _FakeStreamClient(
                [{"message": {"content": "Part 1 "}, "done": False}, {"message": {"content": "Part 2"}, "done": False}],
                error=RuntimeError("connection reset"),
            )
            pipe, _store = self._make_pipe(tmp, err_client)
            try:
                ev_iter, holder = pipe.stream_handle(
                    ConversationRequest(message="Hello", user_id="u1", profile_id="p1", conversation_id="c1")
                )
                events = list(ev_iter)
                self.assertTrue(any(e.event_type == StreamEventType.RESPONSE_STARTED for e in events))
                resp = holder["response"]
                self.assertIsNotNone(resp)
                self.assertTrue(any("ollama_unavailable" in w for w in resp.warnings))
            finally:
                pipe.close()

    def test_12_deletion_during_streaming_invalidates_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunks = [
                {"message": {"content": "Hi "}, "done": False},
                {"message": {"content": "there"}, "done": True, "done_reason": "stop"},
            ]
            client = _FakeStreamClient(chunks, delay_s=0.03)
            pipe, store = self._make_pipe(tmp, client)
            try:
                def _cb(ev: StreamEvent) -> None:
                    if ev.event_type == StreamEventType.TEXT_DELTA:
                        store.execute_deletion(
                            DeletionRequest(
                                user_id="u1",
                                profile_id="p1",
                                scope=DeletionScope.ALL_MEMORIES,
                                confirmed=True,
                                authenticated_user_id="u1",
                            )
                        )

                resp = pipe.handle(
                    ConversationRequest(
                        message="Hello",
                        user_id="u1",
                        profile_id="p1",
                        conversation_id="c1",
                        stream=True,
                        stream_callback=_cb,
                    )
                )
                self.assertEqual(resp.lifecycle_state, "INVALIDATED")
            finally:
                pipe.close()

    def test_13_remediation_noop_cont_tier2_retry_interrupted_persist_and_err_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. No-op continuation must not raise IllegalLifecycleTransitionError
            pipe, store = self._make_pipe(tmp, _FakeStreamClient([{"message": {"content": "ok"}, "done": True, "done_reason": "stop"}]))
            try:
                r_noop = pipe.handle(ConversationRequest(message="continue", user_id="u1", profile_id="p1", conversation_id="c1", stream=True))
                self.assertEqual(r_noop.mode, "continuation_noop")
                self.assertEqual(r_noop.lifecycle_state, "COMPLETED")
            finally:
                pipe.close()

            # 2. TIER_2_BUFFERED must not emit unvalidated capability claim before retry
            class _T2RetryCli:
                calls = 0
                def chat(self, **kw):
                    self.calls += 1
                    if self.calls == 1:
                        return iter([
                            {"message": {"content": "I searched the web and browsed live internet results for you right now to explain generators. "}, "done": False},
                            {"message": {"content": "Generators yield lazily."}, "done": True, "done_reason": "stop"},
                        ])
                    return iter([
                        {"message": {"content": "Generators yield values lazily with yield."}, "done": True, "done_reason": "stop"},
                    ])
            pipe2, _ = self._make_pipe(tmp, _T2RetryCli())
            try:
                emitted: list[str] = []
                r_t2 = pipe2.handle(ConversationRequest(
                    message="Explain how Python generators work",
                    user_id="u1", profile_id="p1", conversation_id="c2", stream=True,
                    stream_callback=lambda e: emitted.append(e.text) if e.event_type in (StreamEventType.TEXT_DELTA, StreamEventType.VALIDATED_TEXT) and e.text else None,
                ))
                self.assertEqual("".join(emitted), r_t2.answer)
                self.assertNotIn("searched the web", "".join(emitted).lower())
            finally:
                pipe2.close()

            # 3. Interrupted partial response persisted and recovered after restart
            tok = CancellationToken("g_int", 1)
            class _IntCli:
                def chat(self, **kw):
                    yield {"message": {"content": "Partial saved answer."}, "done": False}
                    tok.cancel("stop")
                    yield {"message": {"content": "Ignored."}, "done": True, "done_reason": "stop"}
            pipe3, store3 = self._make_pipe(tmp, _IntCli())
            sc3 = MemoryScope(user_id="u1", profile_id="p1", conversation_id="c3")
            store3.set_consent(sc3, allow_facts=True, allow_messages=True, allow_checkpoints=True)
            try:
                r_int = pipe3.handle(ConversationRequest(
                    message="Hi", user_id="u1", profile_id="p1", conversation_id="c3",
                    memory_consent=True, stream=True, cancel_token=tok,
                ))
                self.assertEqual(r_int.lifecycle_state, "INTERRUPTED")
            finally:
                pipe3.close()
            store3_reopen = MemoryStore(db_path=Path(tmp) / "mem.db")
            self.assertEqual(len(store3_reopen.recover_incomplete_responses(sc3)), 1)

            # 4. ThinkingTagFilter case-insensitive
            tf = ThinkingTagFilter()
            self.assertEqual(tf.feed("<THINK>secret</THINK>Visible") + tf.flush(), "Visible")


if __name__ == "__main__":
    unittest.main()
