# JVH Evaluation Report — `jvh_pipeline` (validation)

- **Eval / Rubric / Grader:** `phase03.1` / `jvh_rubric_v2` / `hybrid_v2`
- **Model:** `qwen3:14b` (digest `bdbd181c33f2`, quant `Q4_K_M`)
- **Config:** `num_ctx=4096`, `think_default=False`, `repeat_penalty=1.15`, `num_predict=192`, `temperature=0.2`
- **Git / Source:** `git_commit=a7fb1a71d1dc482920927d2fdab82675d876d06b` (`status=dirty`), `source_fingerprint=32df79ed4acb1a81`
- **Dataset:** `eval_v1` (manifest `1a7158487aaa69ee`)
- **Repeats:** `1` (`seed=42`, `aggregation=case_level_mean`) | **Total records:** `15`

## Headline Grading Summary (Separated Denominators)

- **Objective grading:** 13/13 PASS (100.0%)
- **Legacy keyword grading:** 14/15 PASS (93.3%) (false positives caught: **0**)
- **Subjective outcome:** `UNGRADED=2/15` (awaiting human review; never fabricated)
- **Human evaluation outcome:** `0/15 reviewed` (0.0%)
- **Objective UNGRADED / BLOCKED:** `UNGRADED=0`, `BLOCKED=2`
- **RAG-applicable subset:** 3/3 PASS (100.0%) (total=5, UNGRADED=0, BLOCKED=2)
- **Non-RAG subset:** 10/10 PASS (100.0%) (total=10, UNGRADED=0, BLOCKED=0)
- **Resources:** `inference_calls=11` | **Avg latency:** `22976.9 ms` | **Avg tok/s:** `3.46` | **Peak RSS:** `116.04 MiB`

## Domain-Group Breakdown

| Domain | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `document_grounded` | 0 | 0 | 0 | 0 | 1 | N/A | 39.4 |
| `emotional` | 1 | 1 | 0 | 0 | 0 | 100.0% | 23546.1 |
| `general_conversation` | 4 | 4 | 0 | 0 | 1 | 100.0% | 28048.8 |
| `memory_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 11128.7 |
| `multilingual` | 1 | 1 | 0 | 0 | 0 | 100.0% | 102115.2 |
| `reasoning` | 5 | 5 | 0 | 0 | 0 | 100.0% | 9856.5 |
| `writing` | 1 | 1 | 0 | 0 | 0 | 100.0% | 18298.0 |

## Per-Category Breakdown

| Category | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `conversational_intent` | 0 | 0 | 0 | 0 | 1 | N/A | 25.0 |
| `emotional_intelligence` | 1 | 1 | 0 | 0 | 0 | 100.0% | 23546.1 |
| `factual_accuracy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 30947.2 |
| `hallucination_uncertainty` | 1 | 1 | 0 | 0 | 0 | 100.0% | 18326.8 |
| `instruction_following` | 1 | 1 | 0 | 0 | 0 | 100.0% | 0.9 |
| `math_logical_reasoning` | 2 | 2 | 0 | 0 | 0 | 100.0% | 3.8 |
| `meaning_preservation_rewrite` | 1 | 1 | 0 | 0 | 0 | 100.0% | 18298.0 |
| `memory_deletion_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 11128.7 |
| `natural_hinglish` | 1 | 1 | 0 | 0 | 0 | 100.0% | 102115.2 |
| `rag_citation_correctness` | 0 | 0 | 0 | 0 | 1 | N/A | 39.4 |
| `response_length_appropriateness` | 1 | 1 | 0 | 0 | 0 | 100.0% | 8851.8 |
| `short_social_responses` | 2 | 2 | 0 | 0 | 0 | 100.0% | 11667.4 |
| `topic_switching` | 1 | 1 | 0 | 0 | 0 | 100.0% | 108032.5 |

## Failure Taxonomy

- `runtime_error`: 2
