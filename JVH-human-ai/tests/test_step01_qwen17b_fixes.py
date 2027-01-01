"""Regression tests for Step 01 Qwen3-1.7B runtime fixes."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from jvh.capabilities import CapabilityRegistry
from jvh.config import MODEL_NAME, get_runtime_config
from jvh.intent import classify_intent
from jvh.validators import validate_emotional_and_safety


class TestStep01Qwen17bFixes(unittest.TestCase):
    def test_default_model_is_qwen3_1_7b_and_env_overridable(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JVH_MODEL", None)
            self.assertEqual(MODEL_NAME, "qwen3:1.7b")
            self.assertEqual(get_runtime_config().model_name, "qwen3:1.7b")
        with patch.dict(os.environ, {"JVH_MODEL": "qwen3:14b"}, clear=False):
            self.assertEqual(get_runtime_config().model_name, "qwen3:14b")

    def test_capabilities_clarifies_current_conversation_access(self) -> None:
        block = CapabilityRegistry(persistent_memory=False).render_prompt_block()
        self.assertIn("cross-session memory", block)
        self.assertIn("DO have access", block)
        self.assertIn("current conversation", block)

    def test_excerpt_queries_route_to_book_explicit(self) -> None:
        dec = classify_intent(
            "According to the excerpts, what was Project Aurora's Phase 1 budget?",
            has_book=True,
        )
        self.assertEqual(dec.should_retrieve, "book_explicit")

    def test_quoted_dont_motivate_me_does_not_trigger_guard(self) -> None:
        ok, tag, _ = validate_emotional_and_safety(
            "Explain the phrase 'don't motivate me' in English.",
            "People say 'believe in yourself' to encourage someone.",
            mode="general_knowledge",
        )
        self.assertTrue(ok, f"Unexpected false positive: {tag}")

    def test_unquoted_no_motivation_still_triggers_guard(self) -> None:
        ok, tag, _ = validate_emotional_and_safety(
            "Please don't motivate me, just give facts.",
            "Stay strong and believe in yourself!",
            mode="emotional_listen",
        )
        self.assertFalse(ok)
        self.assertEqual(tag, "unwanted_motivational_platitude")


if __name__ == "__main__":
    unittest.main()
