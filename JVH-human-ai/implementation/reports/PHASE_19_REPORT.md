# Phase 19 Report — Versioned Hybrid RAG, PDF Ingestion & Book Intelligence

**Phase:** `19` (`GAP-D4-002`, `GAP-016`, `NEW-005`, `IND-05`, `IND-08`, `FEAT-105..118`, `GAP-RAG-004..017, 025..035`, Day 4 Prompt 17)  
**Date:** `2026-12-31`  
**Status:** `IMPLEMENTED_VERIFIED` *(awaiting independent verification; deterministic ingestion, versioned index validation, hierarchical representation, chunking A–D, typed `RetrievalPlan`, adaptive hybrid/entity/chapter/whole-document retrieval, MMR diversity, conversational rewriting, EN/HI/Hinglish normalization, Phase 07 deletion-epoch fencing, and pipeline integration all passed; live neural embedding & `qwen3:1.7b` generation unrun because `/usr/bin/python3` lacks `ollama`, `faiss`, `pymupdf`, `sentence-transformers`)*  
**Source Fingerprint (`jvh/*.py`):** `0fdce952a66264d3` *(matches [phase19_experiments.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase19/phase19_experiments.json))*  
**Environment:** Python `3.14.4` · SQLite · `SCHEMA_VERSION = 4` *(preserved — zero migrations)*  
**Real `data/memory.db` SHA-256 (start & end):** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*

---

## 1. Existing RAG Architecture Audit (Task 1)

| Issue Investigated | Classification | Evidence |
|---|---|---|
| Unversioned cached indexes (`data/books/*/chunks.json` lacking manifest, `doc_id`, `chapter`, `chunk_id`) | **CONFIRMED** (`IND-05`) | Inspected `b5014f14d5fd51aa` (`Attitude-is-everything.pdf`) & `bc40e3faf76cdae9` (`war-and-peace_book.pdf`): `chunk0_keys=['page', 'text']`, zero manifest/version fields; `rag.py:is_book_indexed()` only checked file existence. |
| Hardcoded book titles in header stripper & missing `doc_id` stamping during ingestion | **CONFIRMED** (`FEAT-111`, `FEAT-112`) | `retrieval.py:40` hardcoded `War and Peace|The Brothers Karamazov`; `rag.py:process_and_index_pdf()` did not stamp `doc_id` or `chunk_id` onto chunks. |
| No typed `RetrievalPlan` or adaptive retrieval strategy per query type | **CONFIRMED** | `jvh/pipeline.py:_conditional_retrieve()` always ran a single retrieval path regardless of entity vs chapter vs whole-document vs exact quotation intent. |
| Orphaned `book_intelligence.py` (`detect_literary_dimensions`, `sort_hits_chronologically`) | **CONFIRMED** | `jvh/pipeline.py` did not import or call `book_intelligence.py`. |
| Neighbor expansion mutating `item["text"]` without separating primary vs neighbor/parent context | **CONFIRMED** (`FEAT-109`) | `retrieval.py:441` overwrote `item["text"]` directly without preserving `primary_text` or deduplicating against selected hits. |
| Phase 04 separate dense/BM25/RRF scoring, empty-evidence abstention, `doc_id` scope filter, & citation validation | **ALREADY_FIXED** (P04) | Verified intact in `jvh/pipeline.py` (`_candidate_is_relevant`, `_validate_candidate_answer`) & `jvh/validators.py` (`classify_claim_support`, `strip_invalid_citations`). |
| Live neural embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), FAISS, PyMuPDF, & live `qwen3:1.7b` generation | **BLOCKED (env)** | Host `/usr/bin/python3` lacks `ollama`, `faiss`, `numpy`, `pymupdf`, `sentence-transformers`; `qwen3:1.7b` (`8f68893c685c`) is installed in Ollama. |
| OCR / table extraction for scanned PDFs (`FEAT-118`) | **DEFERRED** (P3) | Explicitly raises `ScannedPDFError` / `UnsupportedDocumentError` rather than silently claiming OCR. |

---

## 2. Research Summary & Local-First Selection (Task 2)

| Pattern / Reference | Core Mechanism | JVH Application | Decision |
|---|---|---|---|
| **Okapi BM25 + RRF** (Cormack et al., 2009) | Rank fusion across sparse & dense channels (`k=60`) | Preserved separate `dense_score`, `bm25_score`, `rrf_score` + added `StemmedBM25Index` | **Adopted** (pure Python) |
| **Parent-Document / Small-to-Big** | Small child chunks for search, larger parent chunks for context | `ChunkStrategy.PARENT_CHILD` + `parent_map` + `attach_non_displacing_context()` | **Adopted** (pure Python) |
| **MMR Diversity** (Carbonell & Goldstein, 1998) | `lambda * rel - (1-lambda) * max_sim` to avoid near-duplicates | `select_diverse_evidence()` (`lambda=0.72`, `dup_jaccard_threshold=0.85`) | **Adopted** (pure Python) |
| **Adaptive-RAG / Hierarchical Coverage** | Route query to strategy by informational goal; report coverage | `RetrievalPlan` (`QueryType`, `RetrievalStrategy`), `_retrieve_chapter`, `_retrieve_whole_document` | **Adopted** (lightweight) |
| **Cross-Encoder Reranker / ColBERT / Neo4j GraphRAG** | Heavy neural reranking / late interaction / external graph DB | Excessive CPU/RAM & dependency footprint for local `qwen3:1.7b` host | **REJECTED / DEFERRED** |

---

## 3. Architecture & Changed Files

### New Files
- [jvh/doc_rag.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/doc_rag.py):
  - **Versioned Indexing & Atomic Storage:** `IndexManifest` (`INDEX_FORMAT_VERSION=2`, `DOC_SCHEMA_VERSION=2`, `PARSER_VERSION="2.0"`, `CLEANING_VERSION="2.0"`, `CHUNKING_VERSION="2.0"`), `validate_index_manifest()`, `load_validated_index()`, `write_json_atomic()`, `IncompatibleIndexError`. Rejects legacy unversioned indexes, incomplete builds, hash mismatches (same filename, changed content), and embedding mismatches.
  - **Document Cleaning & Explicit Format Checks:** `clean_document_text()`, `detect_repeated_lines_v2()`, `check_supported_document()`, `UnsupportedDocumentError`, `ScannedPDFError`. Preserves names, numbers, dates, negation, and exact quotations.
  - **Hierarchical Representation & Chunking A–D:** `StructuralLevel` (`DOCUMENT`, `CHAPTER`, `SECTION`, `SUBSECTION`, `PARAGRAPH`, `PASSAGE`), `StructuralNode`, `build_document_hierarchy()` (marks fallback segmentation `is_generated_label=True`), `ChunkStrategy` (`FIXED_SIZE`, `PARAGRAPH_AWARE`, `HIERARCHICAL`, `PARENT_CHILD`), `chunk_document_pages()`.
  - **Typed `RetrievalPlan` & Query Rewriting:** `QueryType` (10 types), `RetrievalStrategy` (7 strategies), `build_retrieval_plan()`, `rewrite_document_query()` (respects `forgotten_terms`), `normalize_multilingual_doc_query()` (EN/HI/Hinglish).
  - **Hybrid Retrieval & Disambiguation:** `HybridDocumentIndex`, `StemmedBM25Index`, `disambiguate_entity_hits()`, `attach_non_displacing_context()`, `select_diverse_evidence()`, `_retrieve_chapter()`, `_retrieve_whole_document()` (with explicit `coverage_ratio`, `regions_covered`, `partial_coverage`).
  - **Privacy & Concurrency:** `DerivedDocumentIndexRegistry` registering with `MemoryStore.register_derived_deletion_handler()` and monotonic per-owner deletion epochs (`is_epoch_valid()`).
- [tests/test_phase19_doc_rag.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/tests/test_phase19_doc_rag.py) (`11` tests)
- [eval/results/phase19/run_phase19_experiments.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase19/run_phase19_experiments.py)
- [eval/results/phase19/phase19_experiments.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase19/phase19_experiments.json)

### Modified Files
- [rag.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/rag.py): Wired `load_validated_index`, `IndexManifest`, `clean_document_text`, `detect_repeated_lines_v2`, `build_document_hierarchy`, `disambiguate_entity_hits`, `select_diverse_evidence`, `write_json_atomic`, and `doc_id`/`chunk_id` stamping.
- [jvh/pipeline.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py): Wired `DerivedDocumentIndexRegistry` (`register_derived_deletion_handler`), `build_retrieval_plan()`, `forgotten_terms` exclusion, deletion-epoch check after retrieval, `book_intelligence.py` (`detect_literary_dimensions`, `sort_hits_chronologically`), and privacy-safe `metrics["rag_plan"]`.
- [implementation/JVH_IMPLEMENTATION_TRACKER.md](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/implementation/JVH_IMPLEMENTATION_TRACKER.md): Updated Phase 19 status.

---

## 4. Controlled Experiments A / B / C (Tasks 7, 24, 25, 27)

Source: [phase19_experiments.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase19/phase19_experiments.json) (`11` retrieval cases + `2` negative `NO_RETRIEVAL` controls + `4` deterministic governance checks):

| Metric | Exp A (Baseline Fixed) | Exp B (Versioned Hybrid) | Exp C (Adaptive Parent-Child — **Selected**) |
|---|---:|---:|---:|
| Recall@5 (`n=11`) | `1.0000` | `1.0000` | **`1.0000`** |
| Precision@5 (`n=11`) | `0.6455` | `0.6455` | **`0.8030`** (+0.1575) |
| MRR (`n=11`) | `0.8667` | `0.8667` | **`0.9394`** (+0.0727) |
| nDCG@5 (`n=11`) | `0.8988` | `0.8988` | **`0.9545`** (+0.0557) |
| Entity Confusion Rate (`n=2`) | `0.0000` | `0.0000` | **`0.0000`** |
| Chapter Accuracy (`n=3`) | `0.6667` | `0.6667` | **`1.0000`** (+0.3333) |
| Multilingual Recall@5 (`n=2`) | `1.0000` | `1.0000` | **`1.0000`** |
| Whole-Doc Region Coverage (`n=1`) | `0.0000` | `0.0000` | **`1.0000`** |
| Unnecessary RAG Activation (`n=2`) | `0/2` | `0/2` | **`0/2`** |
| Median / P95 Retrieval Latency | `0.025 / 0.150 ms` | `0.022 / 0.032 ms` | **`0.013 / 0.069 ms`** |
| Governance Checks | — | — | **4/4** (`fabricated_citation_stripped=True`, `legacy_unversioned_index_rejected=True`, `deletion_epoch_invalidated=True`) |

---

## 5. Verification Results (Task 28)

- **Compile check:** `python3 -m compileall -q jvh rag.py retrieval.py book_intelligence.py main.py app.py tests eval/results/phase19` → **`EXIT 0`**
- **Phase 19 suite (`tests/test_phase19_doc_rag.py`):** **`11/11 OK`** (`0.094s`)
- **Phase 04–18 regression suite (in-memory `ollama` stub + `test_phase14_writing.py`):** **`266/266 OK`** (`1.174s`) + **`10/10 OK`** (`0.078s`) → **Total `287/287 OK`**
- **Real `data/memory.db` SHA-256 (start & end):** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*
- **Real `data/books/*`:** Untouched (existing legacy indexes in `data/books/` were inspected read-only and never modified or deleted).
- **Constraints:** Zero model downloads, zero commits/pushes, zero real DB edits, Phase 20 not started.

---

## 6. Limitations & Phase 20 Readiness

1. **Live neural embedding & `qwen3:1.7b` generation unrun:** `/usr/bin/python3` lacks `ollama`, `faiss`, `numpy`, `pymupdf`, and `sentence-transformers`; `rag.py` neural indexing and end-to-end `qwen3:1.7b` RAG generation remain to be run in an environment with those packages installed.
2. **Legacy `data/books/*` indexes:** Existing pre-Phase-19 indexes (`b5014f14d5fd51aa`, `bc40e3faf76cdae9`) will be flagged as `missing_version_manifest` by `load_validated_index()` and require explicit rebuild before use under the versioned schema.
3. **Scanned PDF / OCR (`FEAT-118`):** Intentionally deferred (P3) per phase boundaries; `ScannedPDFError` is raised explicitly.
4. **Phase 20 Readiness:** Ready for **independent verification of Phase 19**, then Phase 20 (Multi-hop evidence retrieval & adaptive query planning).

