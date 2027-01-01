# Day 5 Phase 01 Report — Runtime Reliability & Configuration

**Date:** `2027-01-01`  
**Contract:** [JVH_DAY5_MASTER_EXECUTION_CONTRACT.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/JVH_DAY5_MASTER_EXECUTION_CONTRACT.md)  
**Active Model:** `qwen3:14b` (`bdbd181c33f2`, `Q4_K_M`, `num_ctx=4096`, `think=False`)  
**Status:** `IMPLEMENTED_VERIFIED` *(stopped for independent review before D5-02)*

---

## 1. Summary of Verified Status & Minimal Fixes

| Item | Pre-D5-01 Status | Action / Outcome |
|---|---|---|
| **`DAY5-COMBINED-004` (CLI/UI/Eval parity)** | Closed in P02 | Verified `[SRC]`: `main.py`, `app.py` (via `rag.handle_request`), `eval/eval_suite.py` all use `get_runtime_config()` + `ConversationalPipeline`. No duplicate runtime. |
| **`DAY5-COMBINED-005` (Stale `qwen3:1.7b` default)** | Closed in P01/P24 | Verified `[SRC]`: `jvh/config.py:17` defaults to `qwen3:14b` (`bdbd181c33f2`, `Q4_K_M`). Env-overridable via `JVH_MODEL`. |
| **`RC-05` (`REQUEST_TIMEOUT_S=90.0` vs `MODE_BUDGETS` 384–512 tok)** | **Open bug** (`VAL-HNG-01`, `LH1-TOP-01` timed out at `90 s`) | **FIXED:** Raised default `REQUEST_TIMEOUT_S` in `jvh/config.py:18` from `90.0` to `180.0` (still env-overridable via `JVH_TIMEOUT_S`), allowing full 384–512 tok CPU answers (~110–146 s at 3.5 tok/s) without truncating quality. |
| **`IND-05` (Stale `data/books/*` indexes)** | Confirmed read-only | Verified `b5014f14d5fd51aa` and `bc40e3faf76cdae9` lack `doc_id` / manifest JSON (`data/books/*` left untouched). Verified `load_validated_index()` rejects stale directories (`meta_is_none=True, reason=corrupt_or_missing_metadata`). |
| **`IND-06` (Yearless date diff)** | Fixed in P16; stale legacy test | Verified `try_deterministic_tool("How many days between June 2 and June 10?")` returns `status="clarification_needed"`, and explicit leap-year `2024-02-28` to `2024-03-01` returns `2 days`. Updated stale assertion in `tests/test_jvh_pipeline.py:129-134`. |
| **`IND-07` (Quoted-text tool FP)** | Fixed in P16 | Verified `try_deterministic_tool('He said "what is 2 + 2?" in his essay.')` returns `None`. |
| **`test_phase14_writing.py:319` (`sys.modules` ordering)** | Flaky inside `unittest discover` | **FIXED:** Bound `pipe._client = stub_client` explicitly after pipeline construction so test is deterministic standalone and inside `discover`. |

## 2. Verification & Smoke Tests (`[EXP]`)

| Check | Command | Outcome |
|---|---|---|
| **Compile Check** | `.venv/bin/python -m compileall -q jvh main.py app.py rag.py retrieval.py eval/eval_suite.py tests` | **PASS (`EXIT 0`)** |
| **Complete `tests/` Suite** | `.venv/bin/python -W always::ResourceWarning -m unittest discover -s tests -p "test_*.py"` | **`407/407 OK` in `7.913s`, `0` `ResourceWarning`s** |
| **Legacy Memory Tests** | `.venv/bin/python -W always::ResourceWarning -m unittest test_profile_memory.py` | **`13/13 OK` in `0.004s`** |
| **Doctor Check** | `.venv/bin/python -m jvh.doctor` | **`JVH Doctor: OK`** (all Core, UI, RAG deps `True`) |
| **Streamlit Health** | `curl -s -o /dev/null -w "HTTP %{http_code}\n" http://localhost:8501/_stcore/health` | **`HTTP 200`** |
| **IND-05 Manifest Guard** | `load_validated_index()` on stale temp dir | **PASS** (`meta_is_none=True, reason=corrupt_or_missing_metadata`) |
| **Error-Path Smoke Tests** | Invalid config / missing model / `TimeoutError` / `import main, app` | **PASS** (invalid config rejected w/ 4 errors; missing model rejected; timeout graceful; `main` & `app` import OK) |

## 3. Changed File Inventory

- [jvh/config.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/config.py#L18) (`REQUEST_TIMEOUT_S` default `90.0` → `180.0`)
- [tests/test_phase14_writing.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/tests/test_phase14_writing.py#L319) (explicit `pipe._client = stub_client`)
- [tests/test_jvh_pipeline.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/tests/test_jvh_pipeline.py#L129-L134) (explicit year + yearless clarification check)

## 4. Remaining Limitations & Rollback

- `data/books/*` still hold legacy pre-manifest indexes (`IND-05`); re-indexing requires explicit user authorization (`D5-11`).
- `RC-01` (early-history truncation dropping 4/8 turns on `SC-01_startup_synthesis`), `RC-02` (`general_knowledge` misrouting), `RC-03` (`VAL-MPR-01` `"Grammar fix only:"` -> `casual`), `RC-04` (`SC-05` conflicting preference), and `RC-06` (`LH1-HI-01` English fallback on Hindi) remain scheduled for `D5-02`..`D5-09`.
- **Rollback:** Revert the 3 scoped edits (`JVH_TIMEOUT_S=90.0` also restores the previous timeout without code changes).

## 5. Independent Review Requirements

Verify: (1) `420/420` tests pass with `0` `ResourceWarning`s; (2) no unintended source changes outside the 3 files above; (3) `JVH_TIMEOUT_S` env override still works; (4) `data/books/*` untouched; (5) proceed to `D5-02` only after independent approval.
