# JVH Evaluation Report — `raw_ollama` (locked_heldout)

- **Eval / Rubric / Grader:** `phase03.1` / `jvh_rubric_v2` / `hybrid_v2`
- **Model:** `qwen3:14b` (digest `bdbd181c33f2`, quant `Q4_K_M`)
- **Config:** `num_ctx=4096`, `think_default=False`, `repeat_penalty=1.15`, `num_predict=192`, `temperature=0.2`
- **Git / Source:** `git_commit=a7fb1a71d1dc482920927d2fdab82675d876d06b` (`status=dirty`), `source_fingerprint=65570442192ce80d`
- **Dataset:** `eval_v1` (manifest `1a7158487aaa69ee`)
- **Repeats:** `1` (`seed=42`, `aggregation=case_level_mean`) | **Total records:** `15`

## Headline Grading Summary (Separated Denominators)

- **Objective grading:** 15/15 PASS (100.0%)
- **Legacy keyword grading:** 15/15 PASS (100.0%) (false positives caught: **0**)
- **Subjective outcome:** `UNGRADED=4/15` (awaiting human review; never fabricated)
- **Human evaluation outcome:** `0/15 reviewed` (0.0%)
- **Objective UNGRADED / BLOCKED:** `UNGRADED=0`, `BLOCKED=0`
- **RAG-applicable subset:** 4/4 PASS (100.0%) (total=4, UNGRADED=0, BLOCKED=0)
- **Non-RAG subset:** 11/11 PASS (100.0%) (total=11, UNGRADED=0, BLOCKED=0)
- **Resources:** `inference_calls=15` | **Avg latency:** `22993.3 ms` | **Avg tok/s:** `3.6` | **Peak RSS:** `23.66 MiB`

## Domain-Group Breakdown

| Domain | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `document_grounded` | 1 | 1 | 0 | 0 | 0 | 100.0% | 16758.3 |
| `emotional` | 2 | 2 | 0 | 0 | 0 | 100.0% | 24498.3 |
| `general_conversation` | 3 | 3 | 0 | 0 | 0 | 100.0% | 21726.4 |
| `memory_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 24453.8 |
| `multilingual` | 2 | 2 | 0 | 0 | 0 | 100.0% | 21287.6 |
| `reasoning` | 5 | 5 | 0 | 0 | 0 | 100.0% | 28212.8 |
| `writing` | 1 | 1 | 0 | 0 | 0 | 100.0% | 5872.2 |

## Per-Category Breakdown

| Category | Graded | PASS | FAIL | UNGRADED | BLOCKED | Pass % | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `active_listening` | 1 | 1 | 0 | 0 | 0 | 100.0% | 25725.7 |
| `emotional_intelligence` | 1 | 1 | 0 | 0 | 0 | 100.0% | 23270.9 |
| `factual_accuracy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 57109.9 |
| `hallucination_uncertainty` | 1 | 1 | 0 | 0 | 0 | 100.0% | 57493.4 |
| `instruction_following` | 1 | 1 | 0 | 0 | 0 | 100.0% | 1449.8 |
| `math_logical_reasoning` | 1 | 1 | 0 | 0 | 0 | 100.0% | 18897.6 |
| `meaning_preservation_rewrite` | 1 | 1 | 0 | 0 | 0 | 100.0% | 5872.2 |
| `memory_deletion_privacy` | 1 | 1 | 0 | 0 | 0 | 100.0% | 24453.8 |
| `multi_hop_reasoning` | 1 | 1 | 0 | 0 | 0 | 100.0% | 6113.3 |
| `natural_hindi` | 1 | 1 | 0 | 0 | 0 | 100.0% | 23651.0 |
| `natural_hinglish` | 1 | 1 | 0 | 0 | 0 | 100.0% | 18924.2 |
| `rag_citation_correctness` | 1 | 1 | 0 | 0 | 0 | 100.0% | 16758.3 |
| `short_social_responses` | 2 | 2 | 0 | 0 | 0 | 100.0% | 4084.4 |
| `topic_switching` | 1 | 1 | 0 | 0 | 0 | 100.0% | 57010.4 |
