"""Focused regression tests for Day 5 Phase 02 (RC-01 history retention & RC-02 synthesis routing)."""

from __future__ import annotations

import os
import tempfile
import types
import unittest

from jvh.config import get_runtime_config
from jvh.context_budget import SELF_SYNTHESIS_RE, select_relevant_history
from jvh.contracts import ConversationRequest
from jvh.memory import MemoryScope, MemoryStore
from jvh.pipeline import ConversationalPipeline
from jvh.router import route_message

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


class TestDay5Phase02DeepConversation(unittest.TestCase):
    def test_01_synthesis_query_retains_all_relevant_history_turns(self) -> None:
        kept, meta = select_relevant_history(
            STARTUP_HISTORY,
            "Accha bata, meri actual problem kya hai?",
            1800,
            context_mode="general",
            keep_recent_pairs=2,
        )
        self.assertEqual(len(kept), 8)
        self.assertEqual(meta["pairs_kept"], 4)
        self.assertEqual(meta["pairs_dropped"], 0)
        joined = " ".join(m["content"] for m in kept)
        self.assertIn("startup", joined.lower())
        self.assertIn("six months", joined.lower())
        self.assertIn("not jealous", joined.lower())
        self.assertIn("motivational quotes", joined.lower())

    def test_02_english_synthesis_query_retains_history(self) -> None:
        for q in (
            "What is my actual problem here?",
            "What's the root cause of all this?",
            "Can you summarize my situation briefly?",
        ):
            self.assertTrue(SELF_SYNTHESIS_RE.search(q), f"Expected match for {q!r}")
            kept, _ = select_relevant_history(STARTUP_HISTORY, q, 1800, context_mode="general", keep_recent_pairs=2)
            self.assertEqual(len(kept), 8)

    def test_03_unrelated_general_query_still_prunes_zero_signal_old_turns(self) -> None:
        unrelated_hist = [
            {"role": "user", "content": "I like spicy pasta with garlic bread."},
            {"role": "assistant", "content": "Sounds delicious!"},
            {"role": "user", "content": "Yesterday I watched a cricket match."},
            {"role": "assistant", "content": "Who won?"},
            {"role": "user", "content": "India won by 4 wickets."},
            {"role": "assistant", "content": "Nice finish!"},
        ]
        kept, _ = select_relevant_history(
            unrelated_hist,
            "What is the capital of France?",
            1800,
            context_mode="general",
            keep_recent_pairs=2,
        )
        # First pair (pasta) should still be pruned when query is unrelated factual QA
        self.assertLess(len(kept), 6)

    def test_04_router_upgrades_reflective_synthesis_with_history(self) -> None:
        dec = route_message("Accha bata, meri actual problem kya hai?", history=STARTUP_HISTORY)
        self.assertEqual(dec.primary_mode, "advice")
        self.assertIn("multi_turn_synthesis", dec.secondary_intents)
        self.assertEqual(dec.language, "hinglish")

    def test_05_pipeline_dispatches_full_history_on_startup_scenario(self) -> None:
        class _Cap:
            def __init__(self) -> None:
                self.calls = []
            def chat(self, **kw):
                self.calls.append(kw)
                return types.SimpleNamespace(
                    message=types.SimpleNamespace(content="Your core problem is outcome uncertainty."),
                    eval_count=7,
                    prompt_eval_count=200,
                    done_reason="stop",
                )

        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(os.path.join(td, "d5_p02.db"))
            scope = MemoryScope(user_id="u_d5", profile_id="p_d5", conversation_id="c_d5")
            store.set_consent(scope, allow_facts=True, allow_messages=True)
            for idx, m in enumerate(STARTUP_HISTORY):
                store.save_message(scope, m["role"], m["content"], position=idx)
            pipe = ConversationalPipeline(config=get_runtime_config(), memory_store=store)
            cap = _Cap()
            pipe._client = cap
            pipe.handle(ConversationRequest(
                message="Accha bata, meri actual problem kya hai?",
                user_id="u_d5", profile_id="p_d5", conversation_id="c_d5",
                history=STARTUP_HISTORY, memory_consent=True,
            ))
            self.assertEqual(len(cap.calls), 1)
            msgs = cap.calls[0]["messages"]
            # system + 8 history turns + 1 current user query = 10 messages!
            self.assertEqual(len(msgs), 10)
            full_text = "\n".join(m["content"] for m in msgs).lower()
            self.assertIn("building my startup for six months", full_text)
            self.assertIn("not jealous", full_text)
            self.assertIn("don't give me motivational quotes", full_text)
            pipe.close()
            store.close()


if __name__ == "__main__":
    unittest.main()
