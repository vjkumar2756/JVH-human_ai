# Phase 24 Report — CPU, RAM & Latency Optimization on Local Hardware

**Date:** `2027-01-01`  
**Phase:** `24` (Built on approved Phase 23 baseline [PHASE_23_INDEPENDENT_REVIEW.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_23_INDEPENDENT_REVIEW.md) — verdict `APPROVED_WITH_MINOR_FOLLOWUPS`)  
**Git HEAD:** `a7fb1a71d1dc482920927d2fdab82675d876d06b`  
**Real `data/memory.db` SHA-256 (start & end):** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*  
**Real `data/books/*`:** Untouched.

---

## 1. Hardware & Runtime Verification (Task 1)

| Component | Verified Value |
|---|---|
| **CPU** | `12th Gen Intel(R) Core(TM) i7-12700` (12 physical cores / 20 logical threads: 8 P-cores `0-15` w/ HT, 4 E-cores `16-19`; 800–4900 MHz; x86_64; AVX2, AVX-VNNI, FMA, F16C, BMI1/2, VAES, SHA_NI) |
| **RAM / Swap** | `15,661.68 MiB` total (`10,143.54 MiB` available pre-load), `2,048.0 MiB` swap (`0.0 MiB` used pre-load) |
| **GPU** | `Intel Corporation AlderLake-S GT1 (rev 0c)` (integrated GPU only; no discrete GPU acceleration) |
| **OS / Python** | Linux `6.8.0-163-generic` (Ubuntu 22.04.1 x86_64), Python `3.10.12` |
| **Ollama Runtime** | `0.40.26` (`ollama` Python `0.6.5`) at `http://localhost:11434` |
| **Configured Model** | `qwen3:14b` (`digest=bdbd181c33f2ed1b31c972991882db3cf4d192569092138a7d29e973cd9debe8`, `14.8B`, `Q4_K_M`, `9.28 GB`, native ctx `40960`, `think_default=False`, `keep_alive="5m"`) |

---

## 2. Performance Path Audit, Profiling & Bottleneck Analysis (Tasks 2–6)

`cProfile` + `tracemalloc` + `EXPLAIN QUERY PLAN` on 25 pipeline turns (`_DeterministicFakeClient`) identified the primary non-LLM bottlenecks, while live `qwen3:14b` probing identified the LLM bottlenecks:

1. **SQLite Connect/PRAGMA/Close Thrashing (Top Non-LLM Bottleneck):** `MemoryStore._connect()` opened and closed `521` connections in `25` turns (`20.8` cycles/turn = `28.6%` of Python/DB CPU time).
2. **Duplicate `classify_intent()` Call:** `pipeline.py` called `route_message()` (which internally calls `classify_intent()`) and then immediately called `classify_intent()` a second time (`50` calls in `25` turns).
3. **`TokenEstimator._raw_conservative_estimate()`:** Ran 3 char-by-char `ord()` generator passes (`322,313` `ord()` calls in `25` turns) with no caching.
4. **Pending Background Job Temp B-Tree Sort:** `EXPLAIN QUERY PLAN` on `background_jobs` pending claim showed `USE TEMP B-TREE FOR ORDER BY`.
5. **Live `qwen3:14b` Bandwidth & Reload Bottlenecks:**
   - Cold load (`num_ctx=4096`): `12,899.13 ms`; `MemAvailable` drops from `10,143.54 MiB` to `1,079.06 MiB` (`574.5 MiB` swap used).
   - Generation is memory-bandwidth bound at **`3.42–3.53 tok/s`** (~`285 ms` per output token); prompt eval is **`38.8–59.8 tok/s`**.
   - Changing `num_thread` or `num_ctx` between requests triggers a **`~10.3 s` model reload** in Ollama.
   - Pure social turns (`"Hi!"`, `"Thanks!"`) incurred full `7.6–18.4 s` LLM calls.

---

## 3. CPU, Context, Residency & Option Experiments (Tasks 7–10)

- **Supported Ollama `0.40.26` Options (`SUPPORTED_OLLAMA_OPTIONS`):** `num_thread`, `num_ctx`, `num_batch`, `num_predict`, `keep_alive`, `repeat_penalty`, `repeat_last_n`, `think` are `SUPPORTED`; `kv_cache_type` and `flash_attention` are `UNVERIFIED_SERVER_ENV_ONLY`.
- **CPU Thread Screening (`qwen3:14b`, `num_ctx=4096`, `seed=42`):**
  - `default` (auto): `47.86 pe_tps`, `3.48 ev_tps`, `572.75 MiB` swap
  - `num_thread=8` (8 P-cores): `45.71 pe_tps`, **`3.50 ev_tps`** (highest generation tok/s)
  - `num_thread=12` (8P+4E): `42.79 pe_tps`, `3.47 ev_tps` (E-core straggler slowdown)
  - `num_thread=16` (8P HT): `49.47 pe_tps`, `3.48 ev_tps`
- **Context Screening (`num_thread=8`):**
  - `num_ctx=2048`: `MemAvailable=2911.15 MiB` (**+344.5 MiB** free RAM vs `4096`), `3.48 ev_tps`
  - `num_ctx=3072`: `MemAvailable=2756.79 MiB` (**+190.2 MiB** free RAM vs `4096`), `3.48 ev_tps`
  - `num_ctx=4096`: `MemAvailable=2566.63 MiB`, `3.47 ev_tps`
- **Residency Finding:** Because changing `num_ctx` or `num_thread` mid-session forces a `~10 s` reload, profiles pin a fixed `num_ctx` and `num_thread` per session.

---

## 4. Implemented Optimizations & Profiles (Tasks 11–31)

1. **Thread-Local SQLite Connection Pooling ([jvh/memory.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/memory.py)):** Added `_PooledSQLiteConn` + `weakref.finalize` + `MemoryStore.close()`, reducing SQLite connections from `521` (`20.8/turn`) to `1` persistent thread-local connection while keeping `PRAGMA foreign_keys = ON`, `BEGIN IMMEDIATE`, and `0` `ResourceWarning`s.
2. **Composite Background Index ([jvh/background.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/background.py)):** Added `idx_bg_jobs_status_prio_created ON background_jobs(status, priority, created_at)`, eliminating `USE TEMP B-TREE FOR ORDER BY`.
3. **Single-Pass Routing & Fast `TokenEstimator` ([jvh/pipeline.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/pipeline.py), [jvh/context_budget.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/context_budget.py)):** Passed `dialogue_state` and `book_hash` directly to `route_message()` (when unmocked) to remove duplicate `classify_intent()`, and added ASCII fast-path + `@lru_cache(maxsize=1024)` to `_raw_conservative_estimate()`.
4. **Reproducible Runtime Profiles ([jvh/config.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/config.py)):** Added `RUNTIME_PROFILES` (`BALANCED`, `LOW_MEMORY`, `LOW_LATENCY`, `QUALITY_PRIORITY`) and `get_runtime_profile()`. `BALANCED` remains default (`num_ctx=4096`, `keep_alive="5m"`).
5. **Safe Deterministic Social Fast-Path ([jvh/pipeline.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/pipeline.py)):** Enabled in `LOW_LATENCY` and `LOW_MEMORY` (opt-in via `JVH_FAST_SOCIAL=1` for `BALANCED`) for unambiguous non-grief, non-book, non-streaming greetings/farewells/acknowledgments in EN/HI/Hinglish.
6. **Resource-Aware Adaptation & Scoped Cache Controls ([jvh/config.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/config.py), [jvh/memory_retrieval.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/memory_retrieval.py), [jvh/episodic.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/episodic.py)):** Added `assess_resource_pressure()` (`NORMAL`/`ELEVATED`/`CRITICAL`), background notification deferral under pressure, and `invalidate_scope()` / `evict_to_max()` on `DerivedMemoryIndex` and `DerivedEpisodicIndex` (resolving `P22-08`).

---

## 5. Controlled Benchmark, Leak & Privacy Results (Tasks 32–40)

Raw artifacts: [baseline_phase23_freeze.json](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/phase24/baseline_phase23_freeze.json), [phase24_experiments.json](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/phase24/phase24_experiments.json), [run_phase24_experiments.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/phase24/run_phase24_experiments.py).

| Metric | Phase 23 Baseline | Phase 24 (`BALANCED`) | Phase 24 (`LOW_LATENCY`) | Delta |
|---|---:|---:|---:|---:|
| **Fake-model FG median (`n=24`)** | `22.341 ms` | `2.024 ms` | `1.907 ms` | **`-90.9%` / `-91.5%`** |
| **Fake-model FG P95 (`n=24`)** | `24.196 ms` | `2.158 ms` | `2.136 ms` | **`-91.1%` / `-91.2%`** |
| **SQLite connections (24–25 turns)** | `521` | `1` | `1` | **`-99.8%`** |
| **Model calls (24-turn mixed)** | `20` | `20` | `12` | **`-40.0%`** (`LOW_LATENCY`) |
| **Live `qwen3:14b` 5-turn total** | — | `78,945.29 ms` | `66,220.33 ms` | **`-16.1%`** *(incl. 10s reload)* |
| **Live `qwen3:14b` greeting / ack** | — | `18,431 / 7,589 ms` | `0.50 / 0.42 ms` | **`-99.99%`** |
| **Live `qwen3:14b` prompt tokens** | — | `1,261` | `864` | **`-31.5%`** |
| **Live `qwen3:14b` post-run free RAM** | `1,079.06 MiB` | `2,161.70 MiB` | `2,746.71 MiB` | **`+585 MiB` vs BALANCED** |

- **Memory Leak Check (`60` cycles):** `net_traced_diff_kib = 39.76 KiB`, `bounded_growth_ok = True`, `1` SQLite connection.
- **Privacy Verification:** `cross_profile_leak = False`, `unauthorized_deletion_denied = True`, `authorized_deletion_ok = True`, `deleted_memory_resurrection = False`.
- **Regression Verification:**
  - `python3 -m compileall -q jvh main.py app.py rag.py retrieval.py eval/eval_suite.py tests` → **`EXIT 0`**
  - Targeted suites (`test_phase24_optimization.py`, `test_phase23_observability.py`, `test_phase22_1_remediation.py`, `test_phase22_background.py`, `test_phase07_4_turn_context_dispatch.py`, `test_profile_memory.py`) → **`69/69 OK` in `0.869s`**, `0` `ResourceWarning`s.
  - `test_phase14_writing.py` (with live Ollama access) → **`10/10 OK` in `0.103s`**, `0` `ResourceWarning`s.
  - `test_phase*.py` (sandboxed) → `332/333 OK` in `2.883s` (down from `11.195s`; only sandboxed `test_phase14_writing.py:328` requires localhost Ollama).

---

## 6. Rollback Procedure (Task 39)

All changes are configuration- and module-scoped with zero schema-breaking migrations (`idx_bg_jobs_status_prio_created` is additive `IF NOT EXISTS`):
- Switch profile back via `JVH_PROFILE=BALANCED` (or `JVH_FAST_SOCIAL=0`, `JVH_RESOURCE_ADAPT=0`).
- Revert `jvh/config.py`, `jvh/memory.py`, `jvh/pipeline.py`, `jvh/context_budget.py`, `jvh/background.py`, `jvh/memory_retrieval.py`, `jvh/episodic.py` via `git checkout -- <file>`.

---

## 7. Phase 25 Readiness

Phase 24 is complete and ready for independent verification. See [PHASE_25_HANDOFF.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_25_HANDOFF.md).
