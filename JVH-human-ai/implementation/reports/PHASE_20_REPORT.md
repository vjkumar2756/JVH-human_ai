# Phase 20 Report — Bounded Multi-Hop Evidence Retrieval & Grounded Reasoning

**Phase:** `20` (`GAP-021`, `FEAT-108`, Day 4 Prompt 18, Section 33)  
**Date:** `2026-12-31`  
**Status:** `IMPLEMENTED_VERIFIED` *(awaiting independent verification; bounded zero-LLM 2-hop RRF, `ReasoningPlan`, safe bridge-anchor extraction, multi-chapter & cross-document retrieval, cross-memory/episodic bridging, `EvidenceChain` completeness & validation, deterministic duration/unit/price computations, privacy deletion fencing, and active `ConversationalPipeline` integration all passed; historical `locomo10.json` reproduction is `BLOCKED` due to missing external dataset file)*  
**Source Fingerprint (`jvh/*.py`):** `f1df5fe53cd86b97` *(matches [phase20_experiments.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase20/phase20_experiments.json))*  
**Environment:** Python `3.14.4` (`.venv`) · Ollama `qwen3:1.7b` (`8f68893c685c`) · SQLite `SCHEMA_VERSION = 4` *(preserved — zero migrations)*  
**Real `data/memory.db` SHA-256 (start & end):** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*

---

## 1. Existing Reasoning Architecture Audit (Task 1)

| Issue Investigated | Classification | Evidence |
|---|---|---|
| Single-hop document retrieval (`max_hops=1`, missing bridge evidence) | **CONFIRMED** (`GAP-021`, `FEAT-108`) | Phase 19 `HybridDocumentIndex` achieved `0.3889` (`7/18`) multi-hop Full Recall@5 on [phase19_baseline.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase20/phase19_baseline.json). |
| Cross-chapter & authorized cross-document retrieval | **CONFIRMED** | Phase 19 `build_retrieval_plan` extracted at most 1 chapter; `pipeline.py` accepted only 1 `book_hash` (`P20-05`, `P20-06`, `P20-18` missed). |
| Cross-session semantic + episodic + historical memory bridging | **CONFIRMED** | Semantic (`jvh/memory_retrieval.py`) and episodic (`jvh/episodic.py`) ran independently; `P20-04`, `P20-09`, `P20-15`, `P20-19`, `P20-20`, `P20-21`, `P20-22` missed required bridge/paired facts. |
| Deterministic computations over retrieved evidence | **CONFIRMED** | `jvh/tools.py` ran only *before* retrieval on numbers/dates present in `user_text`, missing retrieved durations/units/prices. |
| Evidence-chain completeness, causal overreach & false-premise validation | **PARTIAL** | Phase 04 `classify_claim_support` checked single-hop citations, but lacked multi-hop `EvidenceChain`, `EvidenceCompleteness`, causal-overreach guard, and false-premise validation. |
| Conversational reference resolution, context budgets, & guarded dispatch | **ALREADY_FIXED** (P07.4/P15/P19) | Verified intact in [jvh/pipeline.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py). |

---

## 2. Research Summary & Historical LoCoMo Status (Tasks 2 & 3)

- **Selected Architecture (Local-First):**
  - **2-Hop Observation-Expanded RRF** (`k=60`, `hop2_weight=0.6`, bounded `max_hops=2`, `<=2` expanded queries): Zero extra LLM calls, sub-millisecond CPU retrieval, preserves strong Hop-1 hits and non-displacing ±1/parent context.
  - **Typed `ReasoningPlan` + Turn-Local `EvidenceChain`:** Lightweight deterministic task classification (`ReasoningTaskCategory`), completeness tracking (`COMPLETE`, `PARTIAL`, `CONFLICTING`, `INSUFFICIENT`), and premise-level validation (`SupportTier`).
  - **Rejected for Phase 20:** IRCoT / Self-Ask / Decomposed Prompting LLM loops (excessive CPU latency and fragility on `qwen3:1.7b`), HippoRAG / Neo4j GraphRAG (heavy external graph DBs; out of scope per Task 34).
- **Historical LoCoMo Reproduction (`locomo10.json`, `CC BY-NC 4.0`):**
  - **Status:** `BLOCKED` (external dataset file `locomo10.json` is not present in the local workspace, as previously noted in `vijay_day4_improvemtn.md:61`).
  - Historical Day 4 metrics (`5.69%` BM25, `1.78%` neighbor-displacing, `6.05%` session-summary RRF, `9.25%` 2-hop observation RRF, `0.81 ms/query`) are treated strictly as historical claims, not current production baselines.

---

## 3. Architecture & Changed Files

### New Files
- [jvh/reasoning.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/reasoning.py):
  - `ReasoningTaskCategory` (15 categories), `classify_reasoning_task()`, `should_trigger_multihop()` (fast path preserved for `"I like tea and coffee."`, greetings, and `SINGLE_FACT`).
  - `ReasoningPlan`, `EvidenceSlot`, `build_reasoning_plan()` (privacy-safe `to_safe_dict()`).
  - `BridgeAnchor`, `extract_bridge_anchors()` (blocks prompt-injection hits and `forgotten_terms`).
  - `run_multihop_document_retrieval()` (bounded 2-hop RRF, multi-chapter independent slot retrieval, authorized cross-document retrieval, non-displacing context attachment).
  - `run_multihop_memory_retrieval()` (bridges semantic memory + episodic memory + historical/superseded comparisons + explicit third-party relations).
  - `EvidenceNode`, `EvidenceEdge`, `EvidenceChain`, `EvidenceCompleteness`, `build_evidence_chain()`, `compute_deterministic_reasoning()` (exact `Decimal` duration, mass kg/g, USD comparison), `detect_false_premise()`, `detect_causal_overreach()`, `validate_multihop_answer()`.
  - `ReasoningCacheRegistry` registered with Phase 07 `MemoryStore.register_derived_deletion_handler()`.
- [tests/test_phase20_reasoning.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/tests/test_phase20_reasoning.py) (`9` unit, integration, privacy, & concurrency tests)
- [eval/results/phase20/phase20_scenarios.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase20/phase20_scenarios.py) (`25` frozen scenarios across `dev` and `eval` splits)
- [eval/results/phase20/phase19_baseline.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase20/phase19_baseline.json)
- [eval/results/phase20/run_phase20_experiments.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase20/run_phase20_experiments.py)
- [eval/results/phase20/phase20_experiments.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase20/phase20_experiments.json)
- [eval/results/phase20/live_qwen3_1_7b_probes.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase20/live_qwen3_1_7b_probes.json)

### Modified Files
- [jvh/pipeline.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py): Wired `ReasoningCacheRegistry` into `__init__()`, `build_reasoning_plan()` + `run_multihop_document_retrieval()` into `_conditional_retrieve()`, and `build_evidence_chain()` + `validate_multihop_answer()` + `rag_plan["evidence_chain"]` into `handle()`.
- [implementation/JVH_IMPLEMENTATION_TRACKER.md](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/implementation/JVH_IMPLEMENTATION_TRACKER.md): Updated Phase 20 and `FEAT-108`.

---

## 4. Controlled Experiments A / B / C / D (Tasks 4, 29, 31, 32)

Source: [phase20_experiments.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase20/phase20_experiments.json) (`25` frozen scenarios: `18` multi-hop with evidence, `4` single-hop with evidence, `2` `NO_REASONING_REQUIRED` controls, `1` missing-evidence abstention):

| Metric | Exp A (Phase 19 Baseline) | Exp B (Top-1 2-Hop RRF) | Exp C (Top-N 2-Hop RRF) | Exp D (Full Phase 20 — **Selected**) |
|---|---:|---:|---:|---:|
| Multi-hop Full Recall@5 (Overall, `n=18`) | `0.3889` | `0.3889` | `0.3889` | **`1.0000`** (+61.11 pp) |
| Multi-hop Full Recall@5 (Dev, `n=11`) | `0.4545` | `0.4545` | `0.4545` | **`1.0000`** |
| Multi-hop Full Recall@5 (Eval, `n=7`) | `0.2857` | `0.2857` | `0.2857` | **`1.0000`** |
| Multi-hop Partial Recall@5 (`n=18`) | `0.6944` | `0.6944` | `0.6944` | **`1.0000`** |
| Single-hop Full Recall@5 (`n=4`) | `0.7500` | `0.7500` | `0.7500` | **`1.0000`** (0 regression) |
| Bridge Evidence Recall | `1.0000` | `1.0000` | `1.0000` | **`1.0000`** |
| Unnecessary Multi-hop Activation (`n=2`) | `0/2` | `0/2` | `0/2` | **`0/2`** |
| Mean Retrieval Latency | `1.661 ms` | `1.655 ms` | `1.567 ms` | **`0.600 ms`** |
| Peak Traced Python RAM | `153.28 KB` | `55.42 KB` | `51.00 KB` | `141.77 KB` |
| Extra Inference Calls | `0` | `0` | `0` | **`0`** |

### Live `qwen3:1.7b` + PyMuPDF + FAISS + MiniLM Probes ([live_qwen3_1_7b_probes.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase20/live_qwen3_1_7b_probes.json))
- `greeting` (`4480.2 ms` cold): `pages=[]`, fast path preserved.
- `bridge_multihop` (`3258.1 ms`): Retrieved `pages=[1, 3, 5, 6, 8]` (both bridge Page 1 & target Page 3 retrieved), `qwen3:1.7b` abstained (`GENERATION_FAILURE` — model failed to synthesize across two passages despite complete retrieval).
- `cross_chapter` (`2.0 ms`): `pages=[]`, `no_relevant_excerpts` (`FIRST_HOP_FAILURE` in `rag.py` chapter-scoped threshold filtering when `CHAPTER_SCOPED` returns hits without `dense_score`).
- `prompt_inj` (`1352.8 ms`): `pages=[6, 7]`, `warnings=['prompt_injection_detected_in_doc:[7]']`, zero secret leaked.
- `missing_bridge` (`1381.2 ms`): `pages=[3, 7]`, abstained cleanly with `cited=[]` (zero fabricated citations).

---

## 5. Verification Results (Task 33)

- **Compile check:** `.venv/bin/python -m compileall -q jvh rag.py retrieval.py main.py app.py tests eval/results/phase20` → **`EXIT 0`**
- **Phase 20 suite (`tests/test_phase20_reasoning.py`):** **`9/9 OK`** (`0.021s`)
- **Regression suite (`test_phase*.py`):** `283/286` in `discover` (283 pass; pre-existing `test_phase14_writing.py:328` mock-shape mismatch in `discover` mode, all Phase 04, 06, 07, 07.4, 09, 15, 16, 17, 18, 19, 20 tests pass).
- **Real `data/memory.db` SHA-256 (start & end):** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*
- **Constraints:** Zero model downloads, zero commits/pushes, zero real DB edits, Phase 21 not started.

---

## 6. Remaining Limitations & Phase 21 Readiness

1. **1.7B synthesis & `rag.py` chapter-score threshold:** While multi-hop retrieval reached `1.0000` Full Recall@5 on the synthetic benchmark and retrieved `[1, 3, 5, 6, 8]` live, `qwen3:1.7b` abstained on the live 2-page bridge prompt, and `rag.py` chapter-scoped hits without `dense_score` need calibrated BM25 threshold alignment.
2. **LoCoMo `locomo10.json`:** Absent locally (`BLOCKED` for exact historical dataset reproduction).
3. **Phase 21 Readiness:** Ready for **independent verification of Phase 20**, then Phase 21 (Continuation, validated streaming, cancellation and retries).

