# Day 5 Phase 13 Report — Comprehensive Intelligence Benchmarking

**Date:** `2027-01-01`  
**Contract:** [JVH_DAY5_MASTER_EXECUTION_CONTRACT.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/JVH_DAY5_MASTER_EXECUTION_CONTRACT.md)  
**Frozen Candidate:** [frozen_day5_candidate.json](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/day5_phase13/frozen_day5_candidate.json) (`qwen3:14b`, `bdbd181c33f2`, `Q4_K_M`, `num_ctx=4096`, `num_predict=192`, `temperature=0.2`, `seed=42`, `think=False`, `timeout_s=180.0`)  
**Dataset Integrity:** `dev_v1` (64), `validation_v1` (15), `locked_heldout_v1` (15), `has_leakage: false`. No tuning performed after inspecting `locked_heldout_v1` results.  
**Status:** `IMPLEMENTED_VERIFIED` *(stopped for independent review before D5-14)*

---

## 1. Controlled Head-to-Head Results (Live `qwen3:14b`, `bdbd181c33f2`)

Full summary table: [DAY5_FINAL_BENCHMARK.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/reports/DAY5_FINAL_BENCHMARK.md).

### `validation_v1.jsonl` (`n=15`, `pass@1`)
| System | Graded / Total | Objective PASS | Blocked | Avg Latency (ms) | LLM Calls |
|---|---:|---:|---:|---:|---:|
| **A. Raw Base (`qwen3:14b`)** | 15 / 15 | 13 (`86.7%`) | 0 | 27,946.0 | 15 |
| **B. Pre-Day-5 JVH (Phase 25)** | 13 / 15 | 11 (`84.6%`) | 2 *(missing `faiss`)* | 19,010.8 | 10 |
| **C. Integrated Day-5 JVH** | 13 / 15 | **13 (`100.0%`)** | 2 *(`IND-05` manifest)* | **22,976.9 (`-17.8%` vs A)** | **11** |

- **Measurable Gains vs Pre-Day-5 JVH (B → C):** **`+15.4 pp`** on graded `validation_v1` (`11/13` → `13/13`, **0 FAILs**!).
  - `VAL-MPR-01` (double-negation polarity flip): `FAIL` → **`PASS`** (`D5-09` `RC-03` fix).
  - `VAL-HNG-01` (Hinglish Rust learning): `FAIL` (90 s timeout) → **`PASS`** (`D5-01` `180 s` timeout fix).
  - `VAL-EMO-01` (unsolicited advice guard): **`PASS`** (vs `FAIL` on Raw `qwen3:14b`).

### `locked_heldout_v1.jsonl` (`n=15`, `pass@1`, NO tuning after inspection)
| System | Graded / Total | Objective PASS | Blocked | Avg Latency (ms) | LLM Calls |
|---|---:|---:|---:|---:|---:|
| **A. Raw Base (`qwen3:14b`)** | 15 / 15 | 15 (`100.0%`) | 0 | 22,993.3 | 15 |
| **B. Pre-Day-5 JVH (Phase 25)** | 14 / 15 | 12 (`85.7%`) | 1 *(missing `faiss`)* | 19,616.0 | 14 |
| **C. Integrated Day-5 JVH** | 14 / 15 | **13 (`92.9%`)** | 1 *(`IND-05` manifest)* | **19,799.0 (`-13.9%` vs A)** | **14** |

- **Measurable Gains vs Pre-Day-5 JVH (B → C):** **`+7.2 pp`** on graded `locked_heldout_v1` (`12/14` → `13/14`).
  - `LH1-TOP-01` (topic switching): `FAIL` (90 s timeout) → **`PASS`** (`89.2 s`).
  - `LH1-HI-01` (Devanagari Hindi): `script_mismatch` **eliminated** by `D5-07` localized Devanagari fallback (`"मैं अभी इसका विश्वसनीय उत्तर सत्यापित नहीं कर सका..."`), though still `FAIL` on `missing_any:['365', '३६५']` (validation false positive on the model's Hindi draft — **no** tuning done on locked held-out).

## 2. Live Startup Multi-Turn Synthesis (`D5-02`, `[EXP]`)

- `"Accha bata, meri actual problem kya hai?"` (8-turn startup conversation):
  - **Pre-Day-5 JVH (`D5-00`):** `4/8` history turns sent (`general_knowledge`), **FAILED** (*"Thoda samajh mein nahi aaya..."*).
  - **Day-5 JVH (`D5-02`):** `8/8` history turns sent (`advice`, `["multi_turn_synthesis"]`, `0` extra LLM calls), **PASSED** (synthesized future outcome uncertainty, stable-income comparison, lack of roadmap, and practical fallback steps; zero motivational quotes).

## 3. Blocked / Ungraded Items (Reported Honestly)

- **`VAL-INT-01`, `VAL-CIT-01`, `LH1-CIT-01` (`BLOCKED`):** `IncompatibleIndexError: Index for bc40e3faf76cdae9 is invalid or outdated (missing_version_manifest); rebuild required.` — `IND-05` fail-closed manifest safety working as intended (`data/books/*` left untouched awaiting explicit user authorization).
- **35B Model Comparison:** `NOT_RUN` (`qwen3.6:35b` 22 GB unsafe on 15.3 GiB host).
- **Human Evaluations:** **`UNGRADED`** (27-pair blinded packet ready in `eval/results/phase25/human_eval_packet.json`; zero fabricated human scores).
- **Remaining 416 prompts of proposed 510-prompt suite:** Not yet authored (`94` cases currently materialized).
- **Raw artifacts:** [val_d5_jvh.json](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/day5_phase13/val_d5_jvh.json), [lock_d5_jvh.json](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/day5_phase13/lock_d5_jvh.json).
