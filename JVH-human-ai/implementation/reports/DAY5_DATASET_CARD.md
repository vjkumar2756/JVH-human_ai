# JVH Day 5 — Dataset Card (Commercial-Safe SFT & DPO Specification)

**Date:** `2027-01-01` · **Current Approved Rows:** **`0`** · **Training Ready:** **`false`**

## 1. Purpose & Scope
Defines the schema and quality gates for a **future, original, human-reviewed, commercial-safe** JVH dataset targeting only verified residual model behavior limitations (NOT personal facts, NOT dynamic RAG knowledge, NOT restricted `CC BY-NC` corpora).

## 2. Candidate Categories (8)
1. Multi-turn synthesis (concise Hinglish/English root-issue synthesis)
2. Natural dialogue (non-repetitive openers, adaptive brevity)
3. Emotional calibration (no unsolicited advice, no fake AI bio, no false reassurance)
4. Social honesty (anti-sycophancy under pushback, balanced perspectives)
5. Preference adherence (`current turn > stored preference`, zero irrelevant personalization)
6. Hinglish (natural Romanized Hindi input → clean Hinglish/English-first output)
7. Authentic writing (minimal edit, meaning/negation/voice preservation)
8. Appropriate clarification (3-way `DIRECT / ASSUME / CLARIFY_ONCE`, contradiction handling)

## 3. Original SFT Schema (JSONL)
```json
{
  "id": "jvh_sft_0001",
  "family_id": "fam_startup_01",
  "split": "train",
  "category": "multi_turn_synthesis",
  "language": "hinglish",
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "license": "original_synthetic_jvh",
  "consent_status": "synthetic_original",
  "text_origin": "USER_ORIGINAL",
  "human_reviewed": false,
  "reviewer_id": null,
  "reviewed_at": null
}
```

## 4. Original DPO Preference-Pair Schema (JSONL)
```json
{
  "id": "jvh_dpo_0001",
  "family_id": "fam_social_01",
  "split": "train",
  "category": "social_honesty",
  "language": "en",
  "prompt": "...",
  "chosen": "...",
  "rejected": "...",
  "reason_tag": "respectful_disagreement_vs_sycophancy",
  "license": "original_synthetic_jvh",
  "consent_status": "synthetic_original",
  "human_reviewed": false,
  "reviewer_id": null,
  "reviewed_at": null
}
```

## 5. Mandatory Quality & Split Gates
- **No synthetic-as-human claims:** `human_reviewed` must stay `false` until an actual human reviewer approves the row.
- **Conversation-family isolation:** All turns/paraphrases sharing a `family_id` must reside in exactly one split (`train`, `validation`, or `locked_heldout`).
- **Zero held-out contamination:** Zero overlap with `datasets/eval/locked_heldout_v1.jsonl` (SHA-256 verified) or future locked Day 5 suites.
- **Zero private user data:** Separate `training_consent=True` required; `AI_SUGGESTION` never treated as human ground truth.
