# JVH Evaluation Report — `jvh_pipeline` (locked_heldout)

- **Eval / Rubric / Grader:** `phase03.1` / `jvh_rubric_v2` / `hybrid_v2`
- **Model:** `qwen3:14b` (digest `bdbd181c33f2`, quant `Q4_K_M`)
- **Config:** `num_ctx=4096`, `think_default=False`, `repeat_penalty=1.15`, `num_predict=192`, `temperature=0.2`
- **Git / Source:** `git_commit=a7fb1a71d1dc482920927d2fdab82675d876d06b` (`status=dirty`), `source_fingerprint=32df79ed4acb1a81`
- **Dataset:** `eval_v1` (manifest `1a7158487aaa69ee`)
- **Repeats:** `1` (`seed=42`, `aggregation=case_level_mean`) | **Total records:** `15`

## Headline Grading Summary (Separated Denominators)

- **Objective grading:** 13/14 PASS (92.9%)
- **Legacy keyword grading:** 14/15 PASS (93.3%) (false positives caught: **0**)
- **Subjective outcome:** `UNGRADED=4/15` (awaiting human review; never fabricated)
- **Human evaluation outcome:** `0/15 reviewed` (0.0%)
- **Objective UNGRADED / BLOCKED:** `UNGRADED=0`, `BLOCKED=1`
- **RAG-applicable subset:** 3/3 PASS (100.0%) (total=4, UNGRADED=0, BLOCKED=1)
- **Non-RAG subset:** 10/11 PASS (90.9%) (total=11, UNGRADED=0, BLOCKED=0)
- **Resources:** `inference_calls=14` | **Avg latency:** `19799.0 ms` | **Avg tok/s:** `3.58` | **Peak RSS:** `111.66 MiB`

## Domain-Group Breakdown

| Domain | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `document_grounded` | 0 | 0 | 0 | 0 | 1 | N/A | 46.5 |
| `emotional` | 2 | 2 | 0 | 0 | 0 | 100.0% | 8519.9 |
| `general_conversation` | 3 | 3 | 0 | 0 | 0 | 100.0% | 33021.2 |
| `memory_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 14507.1 |
| `multilingual` | 2 | 1 | 1 | 0 | 0 | 50.0% | 30373.6 |
| `reasoning` | 5 | 5 | 0 | 0 | 0 | 100.0% | 19366.8 |
| `writing` | 1 | 1 | 0 | 0 | 0 | 100.0% | 8746.4 |

## Per-Category Breakdown

| Category | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `active_listening` | 1 | 1 | 0 | 0 | 0 | 100.0% | 6502.0 |
| `emotional_intelligence` | 1 | 1 | 0 | 0 | 0 | 100.0% | 10537.8 |
| `factual_accuracy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 54009.4 |
| `hallucination_uncertainty` | 1 | 1 | 0 | 0 | 0 | 100.0% | 27358.3 |
| `instruction_following` | 1 | 1 | 0 | 0 | 0 | 100.0% | 4376.5 |
| `math_logical_reasoning` | 1 | 1 | 0 | 0 | 0 | 100.0% | 6.4 |
| `meaning_preservation_rewrite` | 1 | 1 | 0 | 0 | 0 | 100.0% | 8746.4 |
| `memory_deletion_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 14507.1 |
| `multi_hop_reasoning` | 1 | 1 | 0 | 0 | 0 | 100.0% | 11083.2 |
| `natural_hindi` | 1 | 0 | 1 | 0 | 0 | 0.0% | 45130.5 |
| `natural_hinglish` | 1 | 1 | 0 | 0 | 0 | 100.0% | 15616.7 |
| `rag_citation_correctness` | 0 | 0 | 0 | 0 | 1 | N/A | 46.5 |
| `short_social_responses` | 2 | 2 | 0 | 0 | 0 | 100.0% | 4919.4 |
| `topic_switching` | 1 | 1 | 0 | 0 | 0 | 100.0% | 89224.9 |

## Failure Taxonomy

- `instruction_violation`: 1
- `runtime_error`: 1
