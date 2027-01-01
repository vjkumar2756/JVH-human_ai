# JVH Day 5 — Fine-Tuning Readiness Decision (`BLOCKED_DATA` / `DEFER_TRAINING`)

**Date:** `2027-01-01` · **Verdict:** **`BLOCKED_DATA`** *(Recommendation: **`DEFER_TRAINING`**)*

## 1. Gate Checklist

| Gate | Requirement | Actual State | Result |
|---|---|---|---:|
| **Commercial License** | Verified commercial-safe license on training rows | `0 / 82` cleared | **FAIL** |
| **Explicit Training Consent** | Separate `training_consent=True` | `0 / 82` cleared | **FAIL** |
| **Human-Reviewed Pool** | `>= 500–1,000` reviewed original examples (initial target) | **`0`** approved rows | **FAIL** |
| **Locked Held-Out Integrity** | Zero leakage + historical files present | `eval_v1` `0` leakage; historical `{chat,rag}_heldout_test.jsonl` missing | **PARTIAL** |
| **Blind Human A/B Baseline** | Qualified human preference ratings vs base model | **`UNGRADED`** (27-pair packet exported) | **FAIL** |
| **Hardware / GPU VRAM** | `24–48 GiB` VRAM GPU for 14B QLoRA/DPO | CPU-only `i7-12700`, `15.3 GiB` RAM, no GPU | **FAIL** |
| **Residual Model Failure Proof** | Persistent failure after architecture + oracle context | Major Day 5 failures (`SC-01`, `VAL-MPR-01`, `VAL-HNG-01`, `LH1-TOP-01`) fixed **without** weight changes | **NOT JUSTIFIED** |

## 2. Proposed Future Pilot Training Plan (Only After ALL Gates Pass)
- **Method:** QLoRA (4-bit NF4 base + LoRA adapters `r=16, alpha=32`) SFT followed by optional DPO on `qwen3:14b` (Apache-2.0) on a single 24–48 GiB cloud GPU (`~4–8` GPU-hours for 1,000 examples).
- **Comparison Protocol:** Frozen `qwen3:14b` + Day 5 JVH vs `qwen3:14b` + adapter + Day 5 JVH on identical locked held-out suite + blind human A/B + privacy/deletion regression gates (`468/468` tests + `11/11` adversarial probes).
- **Rollback:** Adapter weights kept strictly separate from base weights; instant rollback by unloading adapter tag.
- **Stopping Criteria:** Stop if adapter fails to improve locked held-out or human A/B, or causes any regression on factual accuracy, negation, Hindi/Hinglish, or privacy invariants.
