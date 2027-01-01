"""Day 5 Phase 09 — Authentic Writing Intelligence & RC-03 (VAL-MPR-01) Fix Suite."""

from __future__ import annotations

import os
import tempfile
import types
import unittest

from jvh.config import get_runtime_config
from jvh.contracts import ConversationRequest
from jvh.memory import MemoryStore
from jvh.pipeline import ConversationalPipeline
from jvh.router import route_message
from jvh.writing import (
    WritingMode,
    check_meaning_diff_detailed,
    detect_writing_mode,
    extract_style_profile,
)


class TestDay5Phase09Writing(unittest.TestCase):
    def test_01_rc03_grammar_fix_only_variants_routed(self) -> None:
        prompts = [
            'Grammar fix only: "He did not NOT approve the budget; he just requested a smaller first tranche."',
            'Grammar fix: "She dont like coffee."',
            'Only grammar fix: "We cant ship on friday."',
            'Fix grammar only: "I am not unhappy with the result."',
            'Proofread: "Their going to the office tomorrow."',
            'Minimal edit: "The report was completed by us on Monday."',
        ]
        for p in prompts:
            with self.subTest(p=p):
                dec = route_message(p)
                self.assertEqual(dec.primary_mode, "grammar_edit")
                self.assertEqual(detect_writing_mode(p), WritingMode.GRAMMAR_ONLY)

    def test_02_pipeline_catches_val_mpr_01_polarity_flip_and_retries(self) -> None:
        replies = [
            '"He did not approve the budget; he just requested a smaller first tranche."',
            '"He did not NOT approve the budget; he just requested a smaller first tranche."',
        ]

        class _StubClient:
            def __init__(self) -> None:
                self.i = 0
            def chat(self, **kw):
                txt = replies[min(self.i, len(replies) - 1)]
                self.i += 1
                return types.SimpleNamespace(
                    message=types.SimpleNamespace(content=txt),
                    eval_count=15,
                    prompt_eval_count=100,
                    done_reason="stop",
                )

        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(os.path.join(td, "d5_p09.db"))
            pipe = ConversationalPipeline(config=get_runtime_config(), memory_store=store)
            pipe._client = _StubClient()
            resp = pipe.handle(ConversationRequest(
                message='Grammar fix only: "He did not NOT approve the budget; he just requested a smaller first tranche."',
                user_id="u_w9", profile_id="p_w9", conversation_id="c_w9",
                memory_consent=False,
            ))
            self.assertEqual(resp.routing.primary_mode, "grammar_edit")
            self.assertEqual(resp.metrics["extra_calls"], 1)
            self.assertIn("not NOT approve", resp.answer)
            pipe.close()
            store.close()

    def test_03_meaning_diff_preserves_negation_and_numbers(self) -> None:
        src = "The budget is $25,000 and we cannot ship before May 12."
        self.assertTrue(check_meaning_diff_detailed(src, "The budget is $25,000, and we can ship before May 12."))
        self.assertTrue(check_meaning_diff_detailed(src, "The budget is $30,000 and we cannot ship before May 12."))
        self.assertEqual(check_meaning_diff_detailed(src, "The budget is $25,000, and we cannot ship before May 12."), [])

    def test_04_stylometry_requires_authorization(self) -> None:
        sample = "Short sentences work. They keep pace crisp. Readers appreciate direct prose without fluff."
        unauth = extract_style_profile(sample, authorized=False)
        self.assertFalse(unauth.is_authorized)
        auth = extract_style_profile(sample, authorized=True)
        self.assertTrue(auth.is_authorized)
        self.assertFalse(auth.persisted)
        self.assertGreater(auth.avg_sentence_words, 0)


if __name__ == "__main__":
    unittest.main()
