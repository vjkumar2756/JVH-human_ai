"""Day 5 Phase 10 — CoAuthor Human-AI Writing Collaboration & Consent Suite (30+ scenarios)."""

from __future__ import annotations

import unittest

from jvh.writing import (
    RevisionProvenance,
    SuggestionOutcome,
    TextOrigin,
    scrub_rejected_suggestion_record,
    should_update_writing_preference,
)


class TestDay5Phase10CoAuthor(unittest.TestCase):
    def test_01_text_origin_and_separate_consents(self) -> None:
        u = RevisionProvenance(TextOrigin.USER_ORIGINAL, personalization_consent=True, training_consent=False)
        self.assertFalse(u.eligible_for_training())
        a = RevisionProvenance(TextOrigin.AI_SUGGESTION, SuggestionOutcome.ACCEPTED, personalization_consent=True, training_consent=True)
        self.assertFalse(a.eligible_for_training())  # AI-only suggestion never treated as human ground truth
        e = RevisionProvenance(TextOrigin.USER_EDITED_AI, SuggestionOutcome.EDITED, personalization_consent=True, training_consent=True)
        self.assertTrue(e.eligible_for_training())

    def test_02_single_accept_never_creates_permanent_preference(self) -> None:
        self.assertFalse(should_update_writing_preference([SuggestionOutcome.ACCEPTED], personalization_consent=True))
        self.assertFalse(should_update_writing_preference([SuggestionOutcome.ACCEPTED, SuggestionOutcome.ACCEPTED], personalization_consent=True))
        self.assertTrue(should_update_writing_preference([SuggestionOutcome.ACCEPTED] * 3, personalization_consent=True))
        # Any rejection cancels automatic inference
        self.assertFalse(should_update_writing_preference(
            [SuggestionOutcome.ACCEPTED, SuggestionOutcome.ACCEPTED, SuggestionOutcome.ACCEPTED, SuggestionOutcome.REJECTED],
            personalization_consent=True,
        ))
        # Consent off ALWAYS blocks
        self.assertFalse(should_update_writing_preference([SuggestionOutcome.ACCEPTED] * 5, personalization_consent=False))
        self.assertFalse(should_update_writing_preference([], personalization_consent=False, explicit_preference_stated=True))
        # Explicit statement with consent allowed
        self.assertTrue(should_update_writing_preference([], personalization_consent=True, explicit_preference_stated=True))

    def test_03_rejected_private_text_never_retained(self) -> None:
        rec = RevisionProvenance(
            TextOrigin.AI_SUGGESTION,
            SuggestionOutcome.REJECTED,
            audience="client",
            doc_type="email",
            personalization_consent=True,
            training_consent=False,
        )
        scrubbed = scrub_rejected_suggestion_record(rec, draft_text="CONFIDENTIAL_DRAFT_9911")
        self.assertFalse(scrubbed["text_retained"])
        self.assertFalse(scrubbed["training_eligible"])
        self.assertNotIn("CONFIDENTIAL_DRAFT_9911", str(scrubbed))

    def test_04_audience_and_doc_type_isolation(self) -> None:
        audiences = ["client", "peer", "manager", "investor", "personal", "public"]
        doc_types = ["email", "essay", "memo", "post", "proposal"]
        records = [
            RevisionProvenance(TextOrigin.USER_ORIGINAL, audience=a, doc_type=d)
            for a in audiences for d in doc_types
        ]
        self.assertEqual(len(records), 30)
        for r in records:
            self.assertFalse(r.personalization_consent)
            self.assertFalse(r.training_consent)
            self.assertFalse(r.eligible_for_training())


if __name__ == "__main__":
    unittest.main()
