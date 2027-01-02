"""Targeted Phase 03 regression tests for writing fidelity, routing, and pragmatics."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jvh.behaviour_spec import (
    BehaviorContext,
    BehavioralMode,
    build_behavioral_system_prompt,
    select_behavioral_rules,
)
from jvh.capabilities import CapabilityRegistry
from jvh.intent import classify_intent
from jvh.router import RouteDecision


def _route(msg: str, *, history=None, has_book: bool = False) -> RouteDecision:
    idec = classify_intent(msg, history=history, has_book=has_book)
    return RouteDecision(
        primary_mode=idec.route_mode,
        secondary_intents=[s.value.lower() for s in idec.secondary_intents],
        should_retrieve=idec.should_retrieve,
        confidence=idec.confidence,
        intent_decision=idec,
    )
from jvh.writing import (
    _extract_numbers_and_words,
    _has_hindi_context,
    check_meaning_diff_detailed,
)


class TestPhase03WritingPragmatics(unittest.TestCase):
    def test_english_do_auxiliary_not_treated_as_hindi_numeral_two(self):
        self.assertFalse(_has_hindi_context("She do not like coffee."))
        self.assertEqual(_extract_numbers_and_words("She do not like coffee."), ())
        self.assertEqual(_extract_numbers_and_words("She does not like coffee."), ())

    def test_english_do_and_the_not_treated_as_hindi(self):
        self.assertFalse(_has_hindi_context("He do not want to attend the call tomorrow."))
        self.assertEqual(_extract_numbers_and_words("He do not want to attend the call tomorrow."), ())

    def test_spelling_fix_yesterday_does_not_trigger_tense_shift(self):
        from jvh.writing import WritingMode, validate_writing_output
        res = validate_writing_output(
            "I recieve the mesage yesterdy.",
            "I receive the message yesterday.",
            mode=WritingMode.GRAMMAR_ONLY,
        )
        self.assertNotIn("tense_shifted", res.hard_issues)

    def test_hindi_and_hinglish_do_numeral_preserved(self):
        self.assertTrue(_has_hindi_context("मुझे दो किताबें चाहिए"))
        self.assertIn("2", _extract_numbers_and_words("मुझे दो किताबें चाहिए"))
        self.assertTrue(_has_hindi_context("mere paas do din hain"))
        self.assertIn("2", _extract_numbers_and_words("mere paas do din hain"))

    def test_grammar_edit_do_not_to_does_not_passes_fidelity(self):
        src = "She do not like going out when it rain heavily."
        dst = "She does not like going out when it rains heavily."
        issues = check_meaning_diff_detailed(src, dst)
        self.assertEqual(issues, [], f"Unexpected failures: {issues}")

    def test_meaning_flip_still_rejected(self):
        src = "She does not approve the proposal."
        dst = "She approves the proposal."
        issues = check_meaning_diff_detailed(src, dst)
        self.assertTrue(len(issues) > 0, "Expected meaning flip to be flagged")

    def test_number_name_date_changes_still_rejected(self):
        self.assertTrue(
            len(check_meaning_diff_detailed(
                "Meet Priya on May 12 with 3 reports.",
                "Meet Priya on May 12 with 5 reports.",
            )) > 0
        )
        self.assertTrue(
            len(check_meaning_diff_detailed(
                "Meet Priya on May 12.",
                "Meet Rahul on May 12.",
            )) > 0
        )
        self.assertTrue(
            len(check_meaning_diff_detailed(
                "Meet Priya on May 12.",
                "Meet Priya on May 14.",
            )) > 0
        )

    def test_implicit_technical_problems_route_to_technical(self):
        for msg in (
            "My Python application keeps crashing.",
            "I can't figure out why my Docker container stops.",
            "This function keeps returning the wrong answer.",
            "My Git push is failing again.",
        ):
            dec = classify_intent(msg, history=[])
            self.assertEqual(dec.route_mode, "technical", f"Expected technical for: {msg!r}, got {dec.route_mode!r}")

    def test_casual_tech_reflections_stay_casual(self):
        for msg in (
            "I finally finished my Go project.",
            "I am thinking about learning Rust.",
        ):
            dec = classify_intent(msg, history=[])
            self.assertEqual(dec.route_mode, "casual", f"Expected casual for: {msg!r}, got {dec.route_mode!r}")

    def test_spelling_fix_routes_to_grammar_edit(self):
        dec = classify_intent("Correct spelling only: I recieve the mesage yesterdy.", history=[])
        self.assertEqual(dec.route_mode, "grammar_edit")

    def test_acknowledgment_directive_blocks_task_invention(self):
        caps = CapabilityRegistry()
        rd = _route("Okay, got it.", history=[], has_book=False)
        res = build_behavioral_system_prompt(rd, caps, user_text="Okay, got it.")
        self.assertIn("Let's get started", res.system_prompt)
        self.assertIn("safety slogans", res.system_prompt)

    def test_explanation_recovery_directive_is_generalized(self):
        caps = CapabilityRegistry()
        rd = _route("I still don't understand, give a simpler explanation.", history=[], has_book=False)
        res = build_behavioral_system_prompt(
            rd, caps, user_text="I still don't understand, give a simpler explanation."
        )
        self.assertIn("accurately matches how the concept works", res.system_prompt)

    def test_technical_directive_present_in_technical_mode(self):
        caps = CapabilityRegistry()
        rd = _route("What command renames a git branch locally?", history=[], has_book=False)
        res = build_behavioral_system_prompt(
            rd, caps, user_text="What command renames a git branch locally?"
        )
        self.assertIn("exact command", res.system_prompt)
        self.assertIn("do NOT dump a numbered checklist", res.system_prompt)


if __name__ == "__main__":
    unittest.main()
