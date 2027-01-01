"""Day 5 Phase 03 — 36-Scenario CLAMBER Clarification, Contradiction & Repair Suite."""

from __future__ import annotations

import unittest

from jvh.intent import (
    ClarificationAction,
    classify_intent,
    detect_contradictory_constraints,
    detect_strategy_rejection,
    evaluate_clarification_decision,
)


class TestDay5Phase03ClarificationAndRepair(unittest.TestCase):
    def test_01_contradictory_constraints_detected(self) -> None:
        cases = [
            ("Write a 20-word comprehensive guide on Docker.", "length_conflict"),
            ("Explain recursion in one line with a detailed essay.", "length_conflict"),
            ("Give me bullet points only with no bullet points.", "format_conflict"),
            ("Summarize this in prose only and only bullets.", "format_conflict"),
            ("Write it in a strictly formal tone using casual slang.", "tone_conflict"),
            ("Don't change any words, just rewrite completely.", "edit_scope_conflict"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                res = detect_contradictory_constraints(text)
                self.assertTrue(res.has_contradiction)
                self.assertIn(expected, res.conflict_types)
                self.assertIsNotNone(res.clarification_question)
                dec = classify_intent(text)
                self.assertTrue(dec.clarification_required)
                self.assertEqual(dec.route_mode, "ambiguous")

    def test_02_quoted_contradictions_do_not_trigger(self) -> None:
        quoted_cases = [
            'Explain what "write a 20-word detailed essay" means.',
            "He wrote 'bullet points only and no bullets' in his test case.",
            "Example input: `strictly formal using casual slang` — why is this conflicting?",
            'Quote: "don\'t change any words and rewrite completely."',
        ]
        for text in quoted_cases:
            with self.subTest(text=text):
                res = detect_contradictory_constraints(text)
                self.assertFalse(res.has_contradiction)

    def test_03_three_way_direct_answer_no_over_clarification(self) -> None:
        hist = [
            {"role": "user", "content": "I am comparing Python and Rust for a CLI tool."},
            {"role": "assistant", "content": "Python is faster to prototype; Rust gives single-binary speed."},
        ]
        direct_cases = [
            ("What is the capital of Japan?", None),
            ("Explain HTTP status code 404.", None),
            ("How does binary search work?", None),
            ("Summarize TCP vs UDP in 3 bullets.", None),
            ("Tell me about Java programming language.", None),
            ("Tell me about Apple iPhone battery life.", None),
            ("Tell me more about that.", hist),
            ("Which one is easier for a beginner?", hist),
            ("Explain that in simple Hinglish.", hist),
            ("What is 25 * 4?", None),
        ]
        for text, h in direct_cases:
            with self.subTest(text=text):
                action, _ = evaluate_clarification_decision(text, history=h)
                self.assertEqual(action, ClarificationAction.DIRECT_ANSWER)

    def test_04_three_way_stated_assumption_on_harmless_polysemy(self) -> None:
        poly_cases = [
            ("Tell me about Apple", "Apple Inc."),
            ("What is Java?", "Java programming"),
            ("Explain Rust", "Rust programming"),
            ("What is Python?", "Python programming"),
            ("Tell me about Spring", "Spring season"),
            ("What is a bank?", "financial bank"),
        ]
        for text, expected_sub in poly_cases:
            with self.subTest(text=text):
                action, note = evaluate_clarification_decision(text)
                self.assertEqual(action, ClarificationAction.ANSWER_WITH_STATED_ASSUMPTION)
                self.assertIn(expected_sub, note or "")

    def test_05_three_way_focused_clarification_on_consequential_ambiguity(self) -> None:
        ambig_cases = [
            "Explain that.",
            "Continue",
            "Tell me about the other option.",
            "Write a 20-word comprehensive guide on Kubernetes.",
            "Format as prose only and bullet points only.",
        ]
        for text in ambig_cases:
            with self.subTest(text=text):
                action, q = evaluate_clarification_decision(text)
                self.assertEqual(action, ClarificationAction.ASK_FOCUSED_CLARIFICATION)
                self.assertIsNotNone(q)
                # Always exactly ONE focused question
                self.assertEqual((q or "").count("?"), 1)

    def test_06_strategy_rejection_and_repair_detection(self) -> None:
        rejects = [
            "I didn't mean that, I wanted a technical example.",
            "Not what I asked.",
            "Stop giving me advice, just listen.",
            "Don't motivate me, give me facts.",
            "Maine ye nahi pucha tha.",
            "Galat samjhe tum.",
            "No, I meant the second option.",
        ]
        for text in rejects:
            with self.subTest(text=text):
                self.assertTrue(detect_strategy_rejection(text))

        non_rejects = [
            "Thanks, that makes total sense!",
            'The book says "you misunderstood" in chapter 2.',
            "What is the boiling point of water?",
        ]
        for text in non_rejects:
            with self.subTest(text=text):
                self.assertFalse(detect_strategy_rejection(text))


if __name__ == "__main__":
    unittest.main()
