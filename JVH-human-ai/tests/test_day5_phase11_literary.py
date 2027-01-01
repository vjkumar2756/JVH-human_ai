"""Day 5 Phase 11 — LiteraryQA Entity Isolation, Speaker Attribution & Chronology Suite."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from jvh.doc_rag import (
    classify_claim_speaker,
    filter_entity_consistent_hits,
    load_validated_index,
    sort_passages_chronologically,
)


class TestDay5Phase11Literary(unittest.TestCase):
    def test_01_entity_isolation_drops_pure_distractor_keeps_target_and_overlap(self) -> None:
        hits = [
            {"page": 12, "text": "Prince Andrei prepared for Austerlitz."},
            {"page": 45, "text": "Natasha attended her first ball in Moscow."},
            {"page": 88, "text": "Andrei and Natasha spoke quietly in the garden."},
            {"page": 102, "text": "The winter road was covered with deep snow."},
        ]
        filtered = filter_entity_consistent_hits(
            hits,
            target_entities=["Andrei"],
            conflicting_entities=["Natasha"],
        )
        pages = [h["page"] for h in filtered]
        self.assertEqual(pages, [12, 88, 102])
        self.assertNotIn(45, pages)

    def test_02_claim_speaker_attribution_and_nested_quotes(self) -> None:
        n = classify_claim_speaker("The regiment crossed the bridge at dawn.", ["Andrei", "Pierre"])
        self.assertEqual(n["claim_source"], "DIRECT_NARRATOR")
        self.assertEqual(n["speaker"], "narrator")

        c = classify_claim_speaker('Pierre said "war solves nothing" to his friend.', ["Andrei", "Pierre"])
        self.assertEqual(c["claim_source"], "CHARACTER_CLAIM")
        self.assertEqual(c["speaker"], "Pierre")

        nested = classify_claim_speaker('Anna replied, "Pierre insisted \'peace is possible\' yesterday."', ["Anna", "Pierre"])
        self.assertEqual(nested["claim_source"], "NESTED_QUOTE")

    def test_03_chronological_sorting(self) -> None:
        passages = [
            {"page": 120, "text": "In 1812 the army marched east."},
            {"page": 5, "text": "In 1805 the salon gathered in Petersburg."},
            {"page": 40, "text": "By 1809 reforms were debated."},
            {"page": 200, "text": "An undated reflection on history."},
        ]
        ordered = sort_passages_chronologically(passages)
        self.assertEqual([p["page"] for p in ordered], [5, 40, 120, 200])

    def test_04_stale_index_manifest_rejected_without_touching_user_books(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "chunks.json").write_text(json.dumps([{"page": 1, "text": "legacy chunk"}]), encoding="utf-8")
            meta, reason = load_validated_index(
                d,
                expected_embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            )
            self.assertIsNone(meta)
            self.assertEqual(reason, "corrupt_or_missing_metadata")


if __name__ == "__main__":
    unittest.main()
