"""Unit & integration tests for Critic Agent Step 03 (Async SHADOW, CP-13/LC-06/IV-05, isolation)."""
from __future__ import annotations

import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import critic_agent
from jvh.config import RuntimeConfig
from jvh.contracts import ConversationRequest
from jvh.memory import MemoryStore
from jvh.pipeline import ConversationalPipeline


class _FakeOllamaClient:
    def __init__(self, reply: str = "Hello there!", **kw):
        self._reply = reply

    def chat(self, **kw):
        return SimpleNamespace(
            message=SimpleNamespace(content=self._reply),
            done_reason="stop",
            prompt_eval_count=12,
            eval_count=4,
            eval_duration=100_000_000,
        )


def _wait_completed(p: ConversationalPipeline, cid: str, uid: str, pid: str, timeout: float = 2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        rec = p.get_last_critic_result(cid, user_id=uid, profile_id=pid)
        if rec and rec.get("status") in ("COMPLETED", "FAILED", "SKIPPED"):
            return rec
        time.sleep(0.01)
    return p.get_last_critic_result(cid, user_id=uid, profile_id=pid)


class TestCriticAsyncShadowStep03(unittest.TestCase):
    def test_off_mode_is_safe_default_and_skips_critic(self) -> None:
        cfg = RuntimeConfig(model_name="qwen3:1.7b", critic_mode="off")
        with tempfile.TemporaryDirectory() as td, patch("jvh.pipeline.ollama.Client", _FakeOllamaClient), patch.object(critic_agent, "analyze_response") as mock_ca:
            ms = MemoryStore(f"{td}/m.db")
            p = ConversationalPipeline(config=cfg, memory_store=ms)
            resp = p.handle(ConversationRequest(message="Tell me about caching.", user_id="u1", profile_id="p1", conversation_id="s1"))
            self.assertTrue(resp.answer)
            mock_ca.assert_not_called()
            self.assertIsNone(p.get_last_critic_result("s1", user_id="u1", profile_id="p1"))
            p.close(); ms.close()

    def test_async_shadow_non_blocking_non_mutating_and_isolated(self) -> None:
        cfg = RuntimeConfig(model_name="qwen3:1.7b", critic_mode="shadow")
        def _slow_critic(*a, **kw):
            time.sleep(0.08)
            return {
                "verdict": "NEEDS_IMPROVEMENT", "intent_understood": True,
                "factual_status": "UNSUPPORTED", "issues": ["Synthetic flag"],
                "unverified_claims": [], "missing_information": [],
                "humanization_issues": [], "improvement_suggestions": [],
                "suggested_response": "DIFFERENT ANSWER",
            }
        with tempfile.TemporaryDirectory() as td, patch("jvh.pipeline.ollama.Client", _FakeOllamaClient), patch.object(critic_agent, "analyze_response", side_effect=_slow_critic):
            ms = MemoryStore(f"{td}/m.db")
            p = ConversationalPipeline(config=cfg, memory_store=ms)
            p._CRITIC_IDLE_SECONDS = 0.0
            t0 = time.perf_counter()
            resp = p.handle(ConversationRequest(message="Explain caching.", user_id="u1", profile_id="p1", conversation_id="s2"))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(resp.answer, "Hello there!")
            # Async enqueue must return well before the 80ms critic sleeps
            self.assertLess(dt_ms, 65.0)
            # Cross-user isolation
            self.assertIsNone(p.get_last_critic_result("s2", user_id="OTHER_USER", profile_id="p1"))
            rec = _wait_completed(p, "s2", "u1", "p1")
            self.assertIsNotNone(rec)
            self.assertEqual(rec["status"], "COMPLETED")
            self.assertEqual(rec["result"]["verdict"], "NEEDS_IMPROVEMENT")
            # Clear removes result cleanly
            p.clear_critic_results("u1", "p1", "s2")
            self.assertIsNone(p.get_last_critic_result("s2", user_id="u1", profile_id="p1"))
            p.close(); ms.close()

    def test_single_worker_reused_and_exception_safe(self) -> None:
        cfg = RuntimeConfig(model_name="qwen3:1.7b", critic_mode="shadow")
        with tempfile.TemporaryDirectory() as td, patch("jvh.pipeline.ollama.Client", _FakeOllamaClient), patch.object(critic_agent, "analyze_response", side_effect=RuntimeError("boom")):
            ms = MemoryStore(f"{td}/m.db")
            p = ConversationalPipeline(config=cfg, memory_store=ms)
            p._CRITIC_IDLE_SECONDS = 0.0
            p.handle(ConversationRequest(message="One.", user_id="u1", profile_id="p1", conversation_id="s3"))
            w1 = p._critic_worker
            rec = _wait_completed(p, "s3", "u1", "p1")
            self.assertEqual(rec["status"], "FAILED")
            p.handle(ConversationRequest(message="Two.", user_id="u1", profile_id="p1", conversation_id="s3"))
            w2 = p._critic_worker
            self.assertIs(w1, w2)
            p.close()
            self.assertFalse(p._critic_worker.is_alive())
            ms.close()

    def test_stale_result_rejected(self) -> None:
        cfg = RuntimeConfig(model_name="qwen3:1.7b", critic_mode="shadow")
        with tempfile.TemporaryDirectory() as td:
            ms = MemoryStore(f"{td}/m.db")
            p = ConversationalPipeline(config=cfg, memory_store=ms)
            p._ensure_critic_state()
            key = ("u1", "p1", "s_stale")
            p._critic_turn_seq[key] = 2
            p._store_critic_record(key, 2, {"status": "COMPLETED", "turn_id": "t2"})
            p._store_critic_record(key, 1, {"status": "COMPLETED", "turn_id": "t1"})
            self.assertEqual(p.get_last_critic_result("s_stale", user_id="u1", profile_id="p1")["turn_id"], "t2")
            p.close(); ms.close()

    def test_step03_fixes_cp13_lc06_iv05(self) -> None:
        # CP-13: informal closures pass without false positive
        for msg in ("Gotta sleep now, gn.", "gnn", "goodnight!", "bye for now", "byeee", "ttyl", "see ya"):
            r = critic_agent.analyze_response(msg, "Good night! Sleep well.", use_llm=False)
            self.assertEqual(r["verdict"], "PASS", f"Failed closure: {msg} -> {r}")
        # Ensure code/URLs not misclassified as closure
        self.assertNotEqual(critic_agent._classify_turn("see https://example.com/gn", False), "closure")

        # LC-06: logical contradictions caught, nuanced statements NOT flagged
        r_lc = critic_agent.analyze_response(
            "Can X be both greater and less than Y?",
            "X is always both strictly greater than Y and strictly less than Y.",
            use_llm=False,
        )
        self.assertEqual(r_lc["verdict"], "NEEDS_IMPROVEMENT")
        r_nuance = critic_agent.analyze_response(
            "Can X be both greater and less than Y?",
            "No, X cannot both be strictly greater than Y and strictly less than Y.",
            use_llm=False,
        )
        self.assertNotEqual(r_nuance["verdict"], "NEEDS_IMPROVEMENT")

        # IV-05: equivalent instruction variations caught
        for u, a in [
            ("Explain REST without any lists.", "- Stateless\n- Uses HTTP"),
            ("Write only in paragraphs.", "1. Fast\n2. Simple"),
            ("Plain text only, avoid markdown.", "**Bold**\n- Bullet"),
            ("Write maximum 5 words.", "This response clearly contains far more than five words."),
            ("Exactly 1 sentence.", "First sentence. Second sentence. Third sentence."),
        ]:
            r_iv = critic_agent.analyze_response(u, a, use_llm=False)
            self.assertEqual(r_iv["verdict"], "NEEDS_IMPROVEMENT", f"Missed IV: {u}")

    def test_manual_mode_does_not_enqueue_shadow(self) -> None:
        cfg = RuntimeConfig(model_name="qwen3:1.7b", critic_mode="manual")
        with tempfile.TemporaryDirectory() as td, patch("jvh.pipeline.ollama.Client", _FakeOllamaClient):
            ms = MemoryStore(f"{td}/m.db")
            p = ConversationalPipeline(config=cfg, memory_store=ms)
            req = ConversationRequest(message="Good night!", user_id="u1", profile_id="p1", conversation_id="sm")
            resp = p.handle(req)
            self.assertIsNone(p.get_last_critic_result("sm", user_id="u1", profile_id="p1"))
            rec = p.run_manual_critic(req, resp)
            self.assertEqual(rec["mode"], "MANUAL")
            self.assertEqual(rec["status"], "COMPLETED")
            p.close(); ms.close()

    def test_risk_classification_and_priority_eviction(self) -> None:
        cfg = RuntimeConfig(model_name="qwen3:1.7b", critic_mode="shadow")
        with tempfile.TemporaryDirectory() as td:
            ms = MemoryStore(f"{td}/m.db")
            p = ConversationalPipeline(config=cfg, memory_store=ms)
            p._CRITIC_QUEUE_MAX = 2
            p._ensure_critic_state()
            # Verify risk labels
            r_low = p._classify_critic_risk(ConversationRequest(message="Hi"), SimpleNamespace(mode="greeting", answer="Hi", warnings=[], evidence=None))
            r_med = p._classify_critic_risk(ConversationRequest(message="Explain recursion"), SimpleNamespace(mode="general_knowledge", answer="It calls itself.", warnings=[], evidence=None))
            r_high = p._classify_critic_risk(ConversationRequest(message="According to the book?"), SimpleNamespace(mode="book_question", answer="Page 4 [Page 4]", warnings=[], evidence=None))
            r_crit = p._classify_critic_risk(ConversationRequest(message="My dad passed away"), SimpleNamespace(mode="emotional_grief", answer="I'm sorry.", warnings=[], evidence=None))
            self.assertEqual((r_low[0], r_med[0], r_high[0], r_crit[0]), ("LOW", "MEDIUM", "HIGH", "CRITICAL"))
            # Queue saturation: 2 LOW/MEDIUM jobs, then 1 CRITICAL evicts lowest-priority
            p._critic_fg_active = 1  # hold worker off during saturation test
            with patch.object(p, "_start_critic_worker"):
                p._enqueue_shadow_critic(ConversationRequest(message="Explain A", user_id="u1", profile_id="p1", conversation_id="q1"), SimpleNamespace(mode="general_knowledge", answer="A", warnings=[], evidence=None, response_id="r1"))
                p._enqueue_shadow_critic(ConversationRequest(message="Hi", user_id="u1", profile_id="p1", conversation_id="q2"), SimpleNamespace(mode="greeting", answer="Hi", warnings=[], evidence=None, response_id="r2"))
                p._enqueue_shadow_critic(ConversationRequest(message="My dad passed away", user_id="u1", profile_id="p1", conversation_id="q3"), SimpleNamespace(mode="emotional_grief", answer="Sorry.", warnings=[], evidence=None, response_id="r3"))
            m = p.critic_metrics()
            self.assertEqual(m["queue_depth"], 2)
            self.assertEqual(m["skipped_by_reason"].get("evicted_queue_full"), 1)
            self.assertEqual(m["high_priority_queued"], 1)
            # Clear removes queued job cleanly
            p.clear_critic_results("u1", "p1", "q3")
            self.assertEqual(p.critic_metrics()["skipped_by_reason"].get("cleared_conversation"), 1)
            p.close(); ms.close()

    def test_ttl_expiration_and_aging(self) -> None:
        cfg = RuntimeConfig(model_name="qwen3:1.7b", critic_mode="shadow")
        with tempfile.TemporaryDirectory() as td:
            ms = MemoryStore(f"{td}/m.db")
            p = ConversationalPipeline(config=cfg, memory_store=ms)
            p._CRITIC_TTL_S = 0.05
            p._ensure_critic_state()
            with patch.object(p, "_start_critic_worker"):
                p._enqueue_shadow_critic(ConversationRequest(message="Explain A", user_id="u1", profile_id="p1", conversation_id="t_exp"), SimpleNamespace(mode="general_knowledge", answer="A", warnings=[], evidence=None, response_id="rx1"))
            time.sleep(0.08)
            p._start_critic_worker()
            p.drain_critic(timeout_s=2.0)
            m = p.critic_metrics()
            self.assertEqual(m["expired"], 1)
            self.assertEqual(m["skipped_by_reason"].get("ttl_expired"), 1)
            # Aging check: older MEDIUM (age=25s) beats fresh HIGH (age=0s)
            now = 100.0
            p._critic_heap = [
                (1, 2, {"priority": 1, "enqueued_at": now, "id": "high_fresh"}),
                (2, 1, {"priority": 2, "enqueued_at": now - 25.0, "id": "med_old"}),
            ]
            chosen = p._pop_best_job_locked(now)
            self.assertEqual(chosen["id"], "med_old")
            p.close(); ms.close()

    def test_step05_empty_evidence_not_high_and_idle_window_gates_llm(self) -> None:
        from jvh.contracts import EvidenceProvenance
        cfg = RuntimeConfig(model_name="qwen3:1.7b", critic_mode="shadow")
        with tempfile.TemporaryDirectory() as td:
            ms = MemoryStore(f"{td}/m.db")
            p = ConversationalPipeline(config=cfg, memory_store=ms)
            # Empty EvidenceProvenance must NOT promote casual chat to HIGH
            r_empty = p._classify_critic_risk(
                ConversationRequest(message="I like coffee more than tea."),
                SimpleNamespace(mode="casual", answer="Coffee is great.", warnings=[], evidence=EvidenceProvenance()),
            )
            self.assertEqual(r_empty[0], "MEDIUM")
            # Real evidence (retrieval_used=True) MUST promote to HIGH
            r_real = p._classify_critic_risk(
                ConversationRequest(message="What is in the report?"),
                SimpleNamespace(mode="general_knowledge", answer="Budget is 100.", warnings=[], evidence=EvidenceProvenance(retrieval_used=True)),
            )
            self.assertEqual(r_real[0], "HIGH")
            # Idle window gates LLM jobs while letting deterministic jobs run immediately
            p._CRITIC_IDLE_SECONDS = 0.25
            p._ensure_critic_state()
            p._critic_last_fg_ts = time.time()
            with patch.object(critic_agent, "analyze_response", return_value={"verdict": "PASS", "factual_status": "UNKNOWN", "issues": [], "unverified_claims": [], "missing_information": [], "humanization_issues": [], "improvement_suggestions": [], "suggested_response": ""}):
                p._enqueue_shadow_critic(
                    ConversationRequest(message="Hi", user_id="u1", profile_id="p1", conversation_id="id_low"),
                    SimpleNamespace(mode="greeting", answer="Hi!", warnings=[], evidence=EvidenceProvenance(), response_id="rl1"),
                )
                p._enqueue_shadow_critic(
                    ConversationRequest(message="Explain recursion", user_id="u1", profile_id="p1", conversation_id="id_med"),
                    SimpleNamespace(mode="general_knowledge", answer="Calls itself.", warnings=[], evidence=EvidenceProvenance(), response_id="rm1"),
                )
                time.sleep(0.08)
                rec_low = p.get_last_critic_result("id_low", user_id="u1", profile_id="p1")
                rec_med = p.get_last_critic_result("id_med", user_id="u1", profile_id="p1")
                self.assertEqual(rec_low["status"], "COMPLETED")
                self.assertEqual(rec_low["verification_level"], "DETERMINISTIC_CHECKED")
                self.assertIn(rec_med["status"], ("QUEUED", "RUNNING"))
                # After idle window passes, LLM job completes
                p.drain_critic(timeout_s=2.0)
                rec_med_done = p.get_last_critic_result("id_med", user_id="u1", profile_id="p1")
                self.assertEqual(rec_med_done["status"], "COMPLETED")
                self.assertEqual(rec_med_done["verification_level"], "LLM_REVIEWED")
            p.close()
            self.assertFalse(p._critic_worker.is_alive())
            ms.close()


if __name__ == "__main__":
    unittest.main()
