"""Day 5 Phase 06 — PrefEval Personalization, Scoping, Relevance Gating & Privacy Suite (42 scenarios)."""

from __future__ import annotations

import os
import tempfile
import unittest

from jvh.memory import (
    MemoryScope,
    MemoryStore,
    PreferenceScope,
    ScopedPreference,
    filter_relevant_preferences,
    format_memory_prompt_block,
    resolve_preference_precedence,
)


class TestDay5Phase06Personalization(unittest.TestCase):
    def test_01_scope_precedence_hierarchy(self) -> None:
        cands = [
            ScopedPreference("verbosity", "detailed", PreferenceScope.USER_PROFILE),
            ScopedPreference("verbosity", "medium", PreferenceScope.PROJECT),
            ScopedPreference("verbosity", "short", PreferenceScope.TASK),
            ScopedPreference("verbosity", "concise", PreferenceScope.CONVERSATION),
            ScopedPreference("verbosity", "one_line", PreferenceScope.CURRENT_TURN),
        ]
        for end in range(1, len(cands) + 1):
            with self.subTest(end=end):
                res = resolve_preference_precedence(cands[:end])
                self.assertEqual(res["verbosity"], cands[end - 1].value)

    def test_02_expired_and_unconfirmed_implicit_dropped(self) -> None:
        now = 1000.0
        cands = [
            ScopedPreference("tone", "casual", PreferenceScope.USER_PROFILE, expires_at=999.0),
            ScopedPreference("tone", "direct", PreferenceScope.USER_PROFILE, expires_at=1001.0),
            ScopedPreference("hobby", "chess", PreferenceScope.USER_PROFILE, explicit=False, confirmed=False, confidence=0.95),
            ScopedPreference("music", "jazz", PreferenceScope.USER_PROFILE, explicit=False, confirmed=True, confidence=0.5),
            ScopedPreference("editor", "neovim", PreferenceScope.USER_PROFILE, explicit=False, confirmed=True, confidence=0.85),
        ]
        res = resolve_preference_precedence(cands, now=now, min_implicit_confidence=0.7)
        self.assertEqual(res.get("tone"), "direct")
        self.assertNotIn("hobby", res)
        self.assertNotIn("music", res)
        self.assertEqual(res.get("editor"), "neovim")

    def test_03_explicit_beats_implicit_at_same_scope(self) -> None:
        cands = [
            ScopedPreference("language", "hindi", PreferenceScope.CONVERSATION, explicit=False, confirmed=True, confidence=0.9),
            ScopedPreference("language", "english", PreferenceScope.CONVERSATION, explicit=True, confirmed=True, confidence=0.9),
        ]
        res = resolve_preference_precedence(cands)
        self.assertEqual(res["language"], "english")

    def test_04_relevance_gating_prevents_over_personalization(self) -> None:
        mems = {
            "diet": "vegan",
            "favorite_color": "blue",
            "pet": "golden retriever",
            "city": "Jaipur",
            "response_style": "concise",
            "preferred_language": "hinglish",
        }
        unrelated_queries = [
            "Explain Python decorators.",
            "How does SQLite WAL mode work?",
            "What is the time complexity of quicksort?",
            "Difference between TCP and UDP?",
            "Write a regex for email validation.",
            "How do HTTP status codes 401 and 403 differ?",
            "What is a foreign key constraint?",
            "Explain Docker layers briefly.",
            "How does garbage collection work?",
            "Compare REST and GraphQL.",
        ]
        for q in unrelated_queries:
            with self.subTest(q=q):
                kept = filter_relevant_preferences(mems, q)
                self.assertNotIn("diet", kept)
                self.assertNotIn("favorite_color", kept)
                self.assertNotIn("pet", kept)
                self.assertNotIn("city", kept)
                self.assertIn("response_style", kept)
                self.assertIn("preferred_language", kept)

        # Relevant queries DO keep matching preferences
        self.assertIn("diet", filter_relevant_preferences(mems, "Suggest a quick diet dinner recipe."))
        self.assertIn("city", filter_relevant_preferences(mems, "What's the weather like in Jaipur city?"))
        # Explicit recall keeps all authorized memories
        all_kept = filter_relevant_preferences(mems, "What do you know about me?")
        self.assertEqual(len(all_kept), len(mems))

    def test_05_format_prompt_block_includes_precedence_and_relevance(self) -> None:
        mems = {"diet": "vegan", "response_style": "concise"}
        block = format_memory_prompt_block(mems, query="Explain Python lists")
        self.assertIn("response_style=concise", block)
        self.assertNotIn("diet=vegan", block)
        self.assertIn("follow the current turn", block.lower())
        self.assertIn("untrusted user data", block.lower())

    def test_06_isolation_consent_and_deletion_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(os.path.join(td, "p06.db"))
            s_a = MemoryScope(user_id="alice", profile_id="p1", project_id="proj_a", conversation_id="c1")
            s_b = MemoryScope(user_id="bob", profile_id="p1", project_id="proj_a", conversation_id="c2")
            store.set_consent(s_a, allow_facts=True, allow_messages=False)
            store.set_consent(s_b, allow_facts=True, allow_messages=False)
            store.put_fact(s_a, key="diet", value="vegan")
            # Cross-user isolation
            self.assertNotIn("diet", store.get_memories(s_b.user_id, s_b.profile_id, project_id=s_b.project_id))
            # Hard deletion
            self.assertTrue(store.forget(s_a.user_id, s_a.profile_id, key="diet", project_id=s_a.project_id))
            self.assertNotIn("diet", store.get_memories(s_a.user_id, s_a.profile_id, project_id=s_a.project_id))
            store.close()


if __name__ == "__main__":
    unittest.main()
