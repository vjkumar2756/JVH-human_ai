# JVH Evaluation Report — `jvh_pipeline` (validation)

- **Eval / Rubric / Grader:** `phase03.1` / `jvh_rubric_v2` / `hybrid_v2`
- **Model:** `qwen3:14b` (digest `bdbd181c33f2`, quant `Q4_K_M`)
- **Config:** `num_ctx=4096`, `think_default=False`, `repeat_penalty=1.15`, `num_predict=192`, `temperature=0.2`
- **Git / Source:** `git_commit=a7fb1a71d1dc482920927d2fdab82675d876d06b` (`status=dirty`), `source_fingerprint=65570442192ce80d`
- **Dataset:** `eval_v1` (manifest `1a7158487aaa69ee`)
- **Repeats:** `1` (`seed=42`, `aggregation=case_level_mean`) | **Total records:** `15`

## Headline Grading Summary (Separated Denominators)

- **Objective grading:** 11/13 PASS (84.6%)
- **Legacy keyword grading:** 12/15 PASS (80.0%) (false positives caught: **0**)
- **Subjective outcome:** `UNGRADED=2/15` (awaiting human review; never fabricated)
- **Human evaluation outcome:** `0/15 reviewed` (0.0%)
- **Objective UNGRADED / BLOCKED:** `UNGRADED=0`, `BLOCKED=2`
- **RAG-applicable subset:** 3/3 PASS (100.0%) (total=5, UNGRADED=0, BLOCKED=2)
- **Non-RAG subset:** 8/10 PASS (80.0%) (total=10, UNGRADED=0, BLOCKED=0)
- **Resources:** `inference_calls=10` | **Avg latency:** `19010.8 ms` | **Avg tok/s:** `3.5` | **Peak RSS:** `50.57 MiB`

## Domain-Group Breakdown

| Domain | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `document_grounded` | 0 | 0 | 0 | 0 | 1 | N/A | 17.4 |
| `emotional` | 1 | 1 | 0 | 0 | 0 | 100.0% | 25320.7 |
| `general_conversation` | 4 | 4 | 0 | 0 | 1 | 100.0% | 20834.7 |
| `memory_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 10680.7 |
| `multilingual` | 1 | 0 | 1 | 0 | 0 | 0.0% | 90100.4 |
| `reasoning` | 5 | 5 | 0 | 0 | 0 | 100.0% | 9152.4 |
| `writing` | 1 | 0 | 1 | 0 | 0 | 0.0% | 9108.2 |

## Per-Category Breakdown

| Category | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `conversational_intent` | 0 | 0 | 0 | 0 | 1 | N/A | 2.6 |
| `emotional_intelligence` | 1 | 1 | 0 | 0 | 0 | 100.0% | 25320.7 |
| `factual_accuracy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 26938.8 |
| `hallucination_uncertainty` | 1 | 1 | 0 | 0 | 0 | 100.0% | 18818.1 |
| `instruction_following` | 1 | 1 | 0 | 0 | 0 | 100.0% | 2.0 |
| `math_logical_reasoning` | 2 | 2 | 0 | 0 | 0 | 100.0% | 1.5 |
| `meaning_preservation_rewrite` | 1 | 0 | 1 | 0 | 0 | 0.0% | 9108.2 |
| `memory_deletion_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 10680.7 |
| `natural_hinglish` | 1 | 0 | 1 | 0 | 0 | 0.0% | 90100.4 |
| `rag_citation_correctness` | 0 | 0 | 0 | 0 | 1 | N/A | 17.4 |
| `response_length_appropriateness` | 1 | 1 | 0 | 0 | 0 | 100.0% | 5476.5 |
| `short_social_responses` | 2 | 2 | 0 | 0 | 0 | 100.0% | 4300.3 |
| `topic_switching` | 1 | 1 | 0 | 0 | 0 | 100.0% | 90093.6 |

## Failure Taxonomy

- `runtime_error`: 2
- `instruction_violation`: 2
