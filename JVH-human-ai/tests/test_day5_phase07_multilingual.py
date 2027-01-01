"""Day 5 Phase 07 — Multilingual, Hindi & Hinglish Intelligence Suite (52 scenarios)."""

from __future__ import annotations

import os
import tempfile
import unittest

from jvh.config import get_runtime_config
from jvh.language import analyze_language_context, detect_language, normalize_query_for_retrieval
from jvh.memory import MemoryStore
from jvh.pipeline import ConversationalPipeline
from jvh.router import route_message


class TestDay5Phase07Multilingual(unittest.TestCase):
    def test_01_hindi_devanagari_detection(self) -> None:
        cases = [
            "पृथ्वी सूर्य के चारों ओर कितने दिनों में घूमती है?",
            "आज मौसम कैसा है?",
            "कृपया इसे संक्षेप में समझाइए।",
            "मुझे इस विषय पर थोड़ी जानकारी चाहिए।",
            "यह काम कल तक पूरा करना है।",
            "मेरा मतलब यह नहीं था।",
            "क्या आप हिंदी में उत्तर दे सकते हैं?",
            "यह समस्या कैसे हल करें?",
            "मुझे थोड़ी मदद चाहिए।",
            "धन्यवाद, यह बहुत उपयोगी था।",
        ]
        for q in cases:
            with self.subTest(q=q):
                self.assertEqual(detect_language(q), "hindi")

    def test_02_hinglish_romanized_and_code_switched_detection(self) -> None:
        cases = [
            "Accha bata, meri actual problem kya hai?",
            "Kal meri naani guzar gayi.",
            "Mujhe Python decorators simple Hinglish mein samjhao.",
            "Yeh error fix karne ka best tarika kya hai?",
            "Aaj ka din kaafi hectic tha yaar.",
            "SQLite WAL mode ka fayda kya hota hai?",
            "Main confused hoon, kya bootstrap karun ya funding loon?",
            "Thoda short mein batao, detailed essay nahi chahiye.",
            "Kya tum is email ko polish kar sakte ho?",
            "Abhi deploy mat karo, pehle tests run karo.",
            "Mera laptop bahut slow chal raha hai.",
            "Is API ka timeout kyun aa raha hai?",
            "Ruk jao, pehle meri baat suno.",
            "Yeh feature production ke liye ready hai kya?",
            "Haan samajh gaya, shukriya.",
        ]
        for q in cases:
            with self.subTest(q=q):
                self.assertEqual(detect_language(q), "hinglish")

    def test_03_english_neutral_negative_controls(self) -> None:
        cases = [
            "Explain how Python dictionaries handle hash collisions.",
            "What is the capital of France?",
            "Summarize TCP vs UDP in three bullets.",
            "How do HTTP 401 and 403 status codes differ?",
            "Write a SQL query to count active users.",
            "What is the time complexity of merge sort?",
            "Compare Docker containers and virtual machines.",
            "How does SQLite WAL mode work?",
            "Draft a concise apology email to a client.",
            "What are the main causes of memory leaks?",
        ]
        for q in cases:
            with self.subTest(q=q):
                self.assertEqual(detect_language(q), "english")

    def test_04_technical_terms_and_negation_preserved_in_retrieval_norm(self) -> None:
        pairs = [
            ("Python decorators samjhao", "python"),
            ("SQLite WAL mode ka fayda", "sqlite"),
            ("JWT token expire nahi hona chahiye", "jwt"),
            ("Docker compose error fix karo", "docker"),
            ("REST API timeout mat badhao", "rest"),
        ]
        for q, term in pairs:
            with self.subTest(q=q):
                norm = normalize_query_for_retrieval(q).lower()
                self.assertIn(term, norm)

    def test_05_explicit_language_request_respected(self) -> None:
        cases = [
            ("Explain recursion in Hindi", "hindi"),
            ("Explain recursion in Hinglish", "hinglish"),
            ("Mujhe SQL samjhao in English", "english"),
        ]
        for q, expected in cases:
            with self.subTest(q=q):
                dec = route_message(q)
                self.assertEqual(dec.explicit_language, expected)

    def test_06_localized_fallback_fixes_rc06_hindi_and_hinglish(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(os.path.join(td, "d5_p07.db"))
            pipe = ConversationalPipeline(config=get_runtime_config(), memory_store=store)

            dec_hi = route_message("पृथ्वी सूर्य के चारों ओर कितने दिनों में घूमती है?")
            fb_hi = pipe._safe_validation_fallback(dec_hi, strict_book=False, retrieval_attempted=False, book_hash=None)
            self.assertRegex(fb_hi, r"[\u0900-\u097F]")
            self.assertNotIn("I couldn't verify", fb_hi)

            dec_hg = route_message("Mujhe Python samjhao.")
            fb_hg = pipe._safe_validation_fallback(dec_hg, strict_book=False, retrieval_attempted=False, book_hash=None)
            self.assertIn("nahi kar paya", fb_hg.lower())
            self.assertNotIn("I couldn't verify", fb_hg)

            dec_en = route_message("Explain recursion.")
            fb_en = pipe._safe_validation_fallback(dec_en, strict_book=False, retrieval_attempted=False, book_hash=None)
            self.assertIn("I couldn't verify", fb_en)

            pipe.close()
            store.close()

    def test_07_language_context_analysis_preserves_metadata(self) -> None:
        for q in ("Mujhe Docker samjhao", "पृथ्वी गोल है", "Explain quicksort"):
            with self.subTest(q=q):
                ctx = analyze_language_context(q)
                self.assertIsNotNone(ctx)
                self.assertTrue(bool(ctx.response_language))


if __name__ == "__main__":
    unittest.main()
