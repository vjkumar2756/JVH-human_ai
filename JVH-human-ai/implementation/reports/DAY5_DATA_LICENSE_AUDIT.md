# JVH Day 5 — Data License & Consent Audit

**Date:** `2027-01-01` · **Auditor:** Automated `validate_dataset.py` + Source Check `[SRC][EXP]`

## 1. Existing Repository Training Candidates (`82` rows)
- **License Check:** `82 / 82` flagged `non_commercial_or_unverified_license_count` (quarantined — **not cleared for commercial training**).
- **Consent Check:** `82 / 82` flagged `invalid_consent_status_count` (**not cleared for training**).
- **PII / Duplicates:** `0` PII hits, `0` exact duplicates, `0` near-duplicates.
- **Approved Pool (`datasets/reviewed/approved_empty.jsonl`):** **`0` rows**.

## 2. 11 Research Sources — Commercial Training Eligibility

| Source | Reported License | Commercial Training Allowed? | Allowed Use in JVH |
|---|---|---|---|
| **JVH Original Consented Dataset** | `original_synthetic_jvh` / explicit opt-in | **YES** *(once reviewed; currently `0` rows)* | Primary training asset |
| **WritingBench** | `Apache-2.0` | Code/prompts yes (verify 3P inputs) | Rubric & eval design |
| **CoAuthor** | `MIT` (interface) | Interface code yes (verify text rights) | Provenance schema design |
| **ELEPHANT** | `CC0-1.0` (avoid raw Reddit) | Prompt/eval methodology yes | Anti-sycophancy eval design |
| **StyleSurvey** | `CC0-1.0` (tools vary) | Survey/taxonomy yes | Stylometry design |
| **ESConv** | `CC BY-NC 4.0` | **NO (Non-Commercial)** | Research/ideas only |
| **PrefEval** | `CC BY-NC 4.0` | **NO (Non-Commercial)** | Research/ideas only |
| **LiteraryQA** | `CC BY-NC 4.0` / `NC-SA 4.0` + Gutenberg | **NO (Non-Commercial)** | Research/ideas only |
| **L3Cube code-mixed-nlp** | `CC BY-NC-SA 4.0` | **NO (Non-Commercial)** | Research/ideas only |
| **CLAMBER** | No `LICENSE` file in root | **NO (Unverified)** | Research/ideas only |
| **MultiChallenge** | No `LICENSE` file in root | **NO (Unverified)** | Research/ideas only |
| **HinGE (`2021.eval4nlp-1.20`)** | Research corpus | **NO (Unverified for commercial)** | Eval methodology only |

*Note: Unresolved licensing terms must undergo qualified legal review before any commercial training or redistribution.*
