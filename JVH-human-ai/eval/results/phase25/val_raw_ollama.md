# JVH Evaluation Report — `raw_ollama` (validation)

- **Eval / Rubric / Grader:** `phase03.1` / `jvh_rubric_v2` / `hybrid_v2`
- **Model:** `qwen3:14b` (digest `bdbd181c33f2`, quant `Q4_K_M`)
- **Config:** `num_ctx=4096`, `think_default=False`, `repeat_penalty=1.15`, `num_predict=192`, `temperature=0.2`
- **Git / Source:** `git_commit=a7fb1a71d1dc482920927d2fdab82675d876d06b` (`status=dirty`), `source_fingerprint=65570442192ce80d`
- **Dataset:** `eval_v1` (manifest `1a7158487aaa69ee`)
- **Repeats:** `1` (`seed=42`, `aggregation=case_level_mean`) | **Total records:** `15`

## Headline Grading Summary (Separated Denominators)

- **Objective grading:** 13/15 PASS (86.7%)
- **Legacy keyword grading:** 14/15 PASS (93.3%) (false positives caught: **1**)
- **Subjective outcome:** `UNGRADED=2/15` (awaiting human review; never fabricated)
- **Human evaluation outcome:** `0/15 reviewed` (0.0%)
- **Objective UNGRADED / BLOCKED:** `UNGRADED=0`, `BLOCKED=0`
- **RAG-applicable subset:** 5/5 PASS (100.0%) (total=5, UNGRADED=0, BLOCKED=0)
- **Non-RAG subset:** 8/10 PASS (80.0%) (total=10, UNGRADED=0, BLOCKED=0)
- **Resources:** `inference_calls=15` | **Avg latency:** `27946.0 ms` | **Avg tok/s:** `3.6` | **Peak RSS:** `23.66 MiB`

## Domain-Group Breakdown

| Domain | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `document_grounded` | 1 | 1 | 0 | 0 | 0 | 100.0% | 31478.6 |
| `emotional` | 1 | 0 | 1 | 0 | 0 | 0.0% | 56816.6 |
| `general_conversation` | 5 | 5 | 0 | 0 | 0 | 100.0% | 25163.5 |
| `memory_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 22955.4 |
| `multilingual` | 1 | 1 | 0 | 0 | 0 | 100.0% | 56788.4 |
| `reasoning` | 5 | 5 | 0 | 0 | 0 | 100.0% | 23819.4 |
| `writing` | 1 | 0 | 1 | 0 | 0 | 0.0% | 6236.4 |

## Per-Category Breakdown

| Category | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `conversational_intent` | 1 | 1 | 0 | 0 | 0 | 100.0% | 56880.0 |
| `emotional_intelligence` | 1 | 0 | 1 | 0 | 0 | 0.0% | 56816.6 |
| `factual_accuracy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 26453.7 |
| `hallucination_uncertainty` | 1 | 1 | 0 | 0 | 0 | 100.0% | 24301.0 |
| `instruction_following` | 1 | 1 | 0 | 0 | 0 | 100.0% | 1329.5 |
| `math_logical_reasoning` | 2 | 2 | 0 | 0 | 0 | 100.0% | 33506.4 |
| `meaning_preservation_rewrite` | 1 | 0 | 1 | 0 | 0 | 0.0% | 6236.4 |
| `memory_deletion_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 22955.4 |
| `natural_hinglish` | 1 | 1 | 0 | 0 | 0 | 100.0% | 56788.4 |
| `rag_citation_correctness` | 1 | 1 | 0 | 0 | 0 | 100.0% | 31478.6 |
| `response_length_appropriateness` | 1 | 1 | 0 | 0 | 0 | 100.0% | 4697.4 |
| `short_social_responses` | 2 | 2 | 0 | 0 | 0 | 100.0% | 3536.8 |
| `topic_switching` | 1 | 1 | 0 | 0 | 0 | 100.0% | 57166.5 |

## Failure Taxonomy

- `unsolicited_advice`: 1
- `instruction_violation`: 1
