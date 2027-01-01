"""Phase 24 regression tests: CPU/RAM optimization, profiles, pooling, caching, and privacy."""

from __future__ import annotations

import gc
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import warnings

from jvh.background import BackgroundJobStore
from jvh.config import (
    RuntimeConfig,
    RuntimeConfigError,
    SUPPORTED_OLLAMA_OPTIONS,
    assess_resource_pressure,
    build_chat_options,
    get_runtime_profile,
    validate_runtime_config,
)
from jvh.context_budget import TokenEstimator
from jvh.contracts import ConversationRequest
from jvh.episodic import DerivedEpisodicIndex
from jvh.memory import MemoryScope, MemoryStore
from jvh.memory_retrieval import DerivedMemoryIndex
from jvh.pipeline import ConversationalPipeline


class _CountingFakeClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return type(
            "FakeResp",
            (),
            {
                "message": type("M", (), {"content": "Model reply."})(),
                "done_reason": "stop",
                "prompt_eval_count": 32,
                "eval_count": 6,
                "eval_duration": 5_000_000,
            },
        )()


class TestPhase24Optimization(unittest.TestCase):
    def test_01_runtime_profiles_and_supported_options(self) -> None:
        for name in ("BALANCED", "LOW_MEMORY", "LOW_LATENCY", "QUALITY_PRIORITY"):
            cfg = get_runtime_profile(name)
            ok, errs, _ = validate_runtime_config(cfg)
            self.assertTrue(ok, f"Profile {name} failed validation: {errs}")
            self.assertEqual(cfg.profile_name, name)
            opts = build_chat_options("casual", cfg)
            self.assertEqual(opts["num_ctx"], cfg.num_ctx)
            if cfg.num_thread is not None:
                self.assertEqual(opts["num_thread"], cfg.num_thread)

        with self.assertRaises(RuntimeConfigError):
            get_runtime_profile("NONEXISTENT_PROFILE")

        bad = RuntimeConfig(num_thread=0)
        ok, errs, _ = validate_runtime_config(bad)
        self.assertFalse(ok)
        self.assertTrue(any("num_thread" in e for e in errs))
        self.assertEqual(SUPPORTED_OLLAMA_OPTIONS["num_thread"], "SUPPORTED")

    def test_02_sqlite_pooling_reuses_connection_and_zero_resource_warnings(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            with tempfile.TemporaryDirectory() as td:
                db = f"{td}/pool.db"
                ms = MemoryStore(db_path=db)
                sc = MemoryScope(user_id="u1", profile_id="p1", conversation_id="c1")
                ms.set_consent(sc, allow_facts=True, allow_messages=True)
                c1 = ms._connect()._conn
                c2 = ms._connect()._conn
                self.assertIs(c1, c2)
                self.assertEqual(c1.execute("PRAGMA foreign_keys").fetchone()[0], 1)
                ms.put_fact(sc, subject="user", key="city", value="Jaipur")
                self.assertEqual(len(ms._pool_conns), 1)
                ms.close()
                del ms
                gc.collect()
        rw = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(len(rw), 0, f"ResourceWarnings: {[str(w.message) for w in rw]}")

    def test_03_bg_pending_index_avoids_temp_btree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = f"{td}/bg.db"
            ms = MemoryStore(db_path=db)
            bg = BackgroundJobStore(ms)
            with sqlite3.connect(db) as conn:
                plan = conn.execute(
                    "EXPLAIN QUERY PLAN SELECT * FROM background_jobs "
                    "WHERE status='PENDING' ORDER BY priority ASC, created_at ASC LIMIT 1"
                ).fetchall()
            plan_txt = " ".join(str(r) for r in plan)
            self.assertNotIn("TEMP B-TREE", plan_txt)
            ms.close()

    def test_04_deterministic_social_fast_path_and_negative_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ms = MemoryStore(db_path=f"{td}/fast.db")
            cfg = get_runtime_profile("LOW_LATENCY")
            pipe = ConversationalPipeline(config=cfg, memory_store=ms)
            client = _CountingFakeClient()
            pipe._client = client
            try:
                r_en = pipe.handle(ConversationRequest(message="Hi!", user_id="u1", profile_id="p1", conversation_id="c1"))
                self.assertTrue(r_en.metrics.get("deterministic_fast_path"))
                self.assertEqual(len(client.calls), 0)

                r_hi = pipe.handle(ConversationRequest(message="नमस्ते", user_id="u1", profile_id="p1", conversation_id="c1"))
                self.assertTrue(r_hi.metrics.get("deterministic_fast_path"))
                self.assertEqual(len(client.calls), 0)

                # Negative control: multi-intent or technical question must invoke model
                r_tech = pipe.handle(ConversationRequest(
                    message="Hi, explain Python decorators clearly.",
                    user_id="u1",
                    profile_id="p1",
                    conversation_id="c1",
                ))
                self.assertFalse(r_tech.metrics.get("deterministic_fast_path", False))
                self.assertEqual(len(client.calls), 1)
            finally:
                pipe.close()

    def test_05_token_estimator_ascii_and_devanagari_parity(self) -> None:
        est = TokenEstimator()
        for sample in ("", "Hello world!", "Explain Python decorators: x = {a: [1, 2]}", "नमस्ते दुनिया, कैसे हैं आप?"):
            n, src = est.count(sample)
            self.assertEqual(src, "estimated")
            if sample:
                self.assertGreater(n, 0)
            else:
                self.assertEqual(n, 0)

    def test_06_resource_pressure_classification_and_cache_eviction(self) -> None:
        with patch("jvh.config.read_host_memory_mb", return_value={"MemTotal": 15661.0, "MemAvailable": 5000.0, "SwapUsed": 0.0}):
            p = assess_resource_pressure()
            self.assertEqual(p["level"], "NORMAL")
            self.assertFalse(p["defer_background"])

        with patch("jvh.config.read_host_memory_mb", return_value={"MemTotal": 15661.0, "MemAvailable": 1200.0, "SwapUsed": 900.0}):
            p = assess_resource_pressure()
            self.assertEqual(p["level"], "ELEVATED")
            self.assertTrue(p["defer_background"])
            self.assertFalse(p["evict_caches"])

        with patch("jvh.config.read_host_memory_mb", return_value={"MemTotal": 15661.0, "MemAvailable": 600.0, "SwapUsed": 1800.0}):
            p = assess_resource_pressure()
            self.assertEqual(p["level"], "CRITICAL")
            self.assertTrue(p["defer_background"])
            self.assertTrue(p["evict_caches"])

    def test_07_scoped_invalidation_and_eviction_on_derived_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ms = MemoryStore(db_path=f"{td}/idx.db")
            dmi = DerivedMemoryIndex(ms)
            dei = DerivedEpisodicIndex(ms)
            self.assertEqual(dmi.invalidate_scope("u1", "p1", project_id="proj1"), 0)
            self.assertEqual(dmi.evict_to_max(10), 0)
            self.assertEqual(dei.invalidate_scope("u1", "p1", project_id="proj1"), 0)
            self.assertEqual(dei.evict_to_max(10), 0)
            dmi.close()
            ms.close()


if __name__ == "__main__":
    unittest.main()
