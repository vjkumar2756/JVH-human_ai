# JVH Evaluation Report — `jvh_pipeline` (locked_heldout)

- **Eval / Rubric / Grader:** `phase03.1` / `jvh_rubric_v2` / `hybrid_v2`
- **Model:** `qwen3:14b` (digest `bdbd181c33f2`, quant `Q4_K_M`)
- **Config:** `num_ctx=4096`, `think_default=False`, `repeat_penalty=1.15`, `num_predict=192`, `temperature=0.2`
- **Git / Source:** `git_commit=a7fb1a71d1dc482920927d2fdab82675d876d06b` (`status=dirty`), `source_fingerprint=65570442192ce80d`
- **Dataset:** `eval_v1` (manifest `1a7158487aaa69ee`)
- **Repeats:** `1` (`seed=42`, `aggregation=case_level_mean`) | **Total records:** `15`

## Headline Grading Summary (Separated Denominators)

- **Objective grading:** 12/14 PASS (85.7%)
- **Legacy keyword grading:** 13/15 PASS (86.7%) (false positives caught: **0**)
- **Subjective outcome:** `UNGRADED=4/15` (awaiting human review; never fabricated)
- **Human evaluation outcome:** `0/15 reviewed` (0.0%)
- **Objective UNGRADED / BLOCKED:** `UNGRADED=0`, `BLOCKED=1`
- **RAG-applicable subset:** 2/3 PASS (66.7%) (total=4, UNGRADED=0, BLOCKED=1)
- **Non-RAG subset:** 10/11 PASS (90.9%) (total=11, UNGRADED=0, BLOCKED=0)
- **Resources:** `inference_calls=14` | **Avg latency:** `19616.0 ms` | **Avg tok/s:** `3.59` | **Peak RSS:** `50.62 MiB`

## Domain-Group Breakdown

| Domain | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `document_grounded` | 0 | 0 | 0 | 0 | 1 | N/A | 1.7 |
| `emotional` | 2 | 2 | 0 | 0 | 0 | 100.0% | 8950.3 |
| `general_conversation` | 3 | 2 | 1 | 0 | 0 | 66.7% | 33317.2 |
| `memory_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 14216.6 |
| `multilingual` | 2 | 1 | 1 | 0 | 0 | 50.0% | 31511.0 |
| `reasoning` | 5 | 5 | 0 | 0 | 0 | 100.0% | 18009.4 |
| `writing` | 1 | 1 | 0 | 0 | 0 | 100.0% | 9100.0 |

## Per-Category Breakdown

| Category | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `active_listening` | 1 | 1 | 0 | 0 | 0 | 100.0% | 7061.5 |
| `emotional_intelligence` | 1 | 1 | 0 | 0 | 0 | 100.0% | 10839.1 |
| `factual_accuracy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 48486.7 |
| `hallucination_uncertainty` | 1 | 1 | 0 | 0 | 0 | 100.0% | 27315.8 |
| `instruction_following` | 1 | 1 | 0 | 0 | 0 | 100.0% | 3431.1 |
| `math_logical_reasoning` | 1 | 1 | 0 | 0 | 0 | 100.0% | 27.5 |
| `meaning_preservation_rewrite` | 1 | 1 | 0 | 0 | 0 | 100.0% | 9100.0 |
| `memory_deletion_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 14216.6 |
| `multi_hop_reasoning` | 1 | 1 | 0 | 0 | 0 | 100.0% | 10785.8 |
| `natural_hindi` | 1 | 0 | 1 | 0 | 0 | 0.0% | 46740.4 |
| `natural_hinglish` | 1 | 1 | 0 | 0 | 0 | 100.0% | 16281.6 |
| `rag_citation_correctness` | 0 | 0 | 0 | 0 | 1 | N/A | 1.7 |
| `short_social_responses` | 2 | 2 | 0 | 0 | 0 | 100.0% | 4928.9 |
| `topic_switching` | 1 | 0 | 1 | 0 | 0 | 0.0% | 90093.9 |

## Failure Taxonomy

- `instruction_violation`: 2
- `script_mismatch`: 1
- `runtime_error`: 1
