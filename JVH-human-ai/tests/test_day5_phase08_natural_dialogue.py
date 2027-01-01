"""Day 5 Phase 08 — Natural Dialogue, Rhythm, Opener Diversity & Casual Formatting Suite (40+ scenarios)."""

from __future__ import annotations

import unittest

from jvh.config import MODE_BUDGETS
from jvh.validators import detect_repetitive_opener, has_excessive_casual_headings


class TestDay5Phase08NaturalDialogue(unittest.TestCase):
    def test_01_adaptive_mode_budgets_proportional(self) -> None:
        self.assertLessEqual(MODE_BUDGETS["greeting"][0], 64)
        self.assertLessEqual(MODE_BUDGETS["farewell"][0], 64)
        self.assertLessEqual(MODE_BUDGETS["acknowledgment"][0], 64)
        self.assertGreater(MODE_BUDGETS["technical"][0], MODE_BUDGETS["casual"][0])
        self.assertGreater(MODE_BUDGETS["advice"][0], MODE_BUDGETS["greeting"][0])

    def test_02_repetitive_opener_detected(self) -> None:
        prev = [
            "I hear you. Let's look at the first point.",
            "That makes sense. Here is a quick summary.",
        ]
        self.assertTrue(detect_repetitive_opener(prev, "I hear you. Take your time with this decision."))
        self.assertTrue(detect_repetitive_opener(prev, "That makes sense. Try checking your logs first."))
        self.assertFalse(detect_repetitive_opener(prev, "Try starting with a 30-day runway check."))
        self.assertFalse(detect_repetitive_opener([], "I hear you."))

    def test_03_excessive_casual_headings_flagged_but_technical_allowed(self) -> None:
        heavily_formatted = "## Summary\nHi there!\n## Details\nHow are you?\n### Next Steps\nLet me know!"
        for m in ("greeting", "farewell", "acknowledgment", "casual", "emotional_listen", "emotional_grief"):
            with self.subTest(mode=m):
                self.assertTrue(has_excessive_casual_headings(heavily_formatted, m))
        # Technical & book explanations ARE allowed structured headings
        for m in ("technical", "general_knowledge", "book_question", "summarization"):
            with self.subTest(mode=m):
                self.assertFalse(has_excessive_casual_headings(heavily_formatted, m))
        # Clean plain casual text passes
        self.assertFalse(has_excessive_casual_headings("Hey! Doing well—what are you working on?", "greeting"))

    def test_04_multi_turn_diverse_dialogue_window(self) -> None:
        turns = [
            "Hey! Good to see you.",
            "Sure, Python lists are mutable while tuples are immutable.",
            "One tradeoff is memory: tuples use slightly less.",
            "If you need dictionary keys, use tuples since they're hashable.",
            "Got it—good luck with the refactor!",
        ]
        history: list[str] = []
        for t in turns:
            self.assertFalse(detect_repetitive_opener(history, t))
            history.append(t)


if __name__ == "__main__":
    unittest.main()
