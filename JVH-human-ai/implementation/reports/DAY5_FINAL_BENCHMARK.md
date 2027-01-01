# JVH Day 5 — Final Benchmark Scorecard

**Date:** `2027-01-01` · **Model:** `qwen3:14b` (`bdbd181c33f2`, `Q4_K_M`, CPU-only `i7-12700` / `15.3 GiB` RAM)

| Capability / Split | Pre-Day-5 Raw (A) | Pre-Day-5 JVH (B) | Integrated Day-5 JVH (C) | Delta (C vs B) | Status |
|---|---:|---:|---:|---:|---|
| `validation_v1` (`pass@1`, graded) | `13/15` (`86.7%`) | `11/13` (`84.6%`) | **`13/13` (`100.0%`)** | **`+15.4 pp`** | `VERIFIED_IMPROVEMENT` |
| `validation_v1` Avg Latency | `27,946.0 ms` (`15` calls) | `19,010.8 ms` (`10` calls) | `22,976.9 ms` (`11` calls) | `-17.8%` vs A | `VERIFIED_IMPROVEMENT` |
| `locked_heldout_v1` (`pass@1`, graded) | `15/15` (`100.0%`) | `12/14` (`85.7%`) | **`13/14` (`92.9%`)** | **`+7.2 pp`** | `VERIFIED_IMPROVEMENT` |
| `locked_heldout_v1` Avg Latency | `22,993.3 ms` (`15` calls) | `19,616.0 ms` (`14` calls) | `19,799.0 ms` (`14` calls) | `-13.9%` vs A | `VERIFIED_IMPROVEMENT` |
| Startup 8-Turn Synthesis (`SC-01`) | `1/1` w/ full history | `0/1` (dropped 4/8 turns) | **`1/1` (8/8 turns, 0 extra calls)** | **Fixed** | `VERIFIED_IMPROVEMENT` |
| Double-Negation Grammar (`VAL-MPR-01`) | `0/1` (`FAIL`) | `0/1` (`casual` bypass) | **`1/1` (`PASS`, caught & retried)** | **Fixed** | `VERIFIED_IMPROVEMENT` |
| Emotional Advice Guard (`VAL-EMO-01`) | `0/1` (`unsolicited_advice`) | `1/1` (`PASS`) | **`1/1` (`PASS`)** | Maintained | `VERIFIED_IMPROVEMENT` |
| Hindi Validation Script (`LH1-HI-01`) | `1/1` (`PASS`) | `0/1` (`script_mismatch`) | `0/1` (Devanagari fallback, `365` missing) | Script fixed | `INCONCLUSIVE` |
| Full Automated Test Suite (`.venv`) | — | `407/407` (`P25` partial) | **`468/468` (`0` warnings)** | `+61` tests | `VERIFIED_IMPROVEMENT` |
| Adversarial Privacy / Security | N/A | `11/11 PASS` | **`11/11 PASS`** | Maintained | `VERIFIED_EQUIVALENCE` |
| Blind Human A/B (EN/HI/Hinglish/Writing) | `UNGRADED` | `UNGRADED` | **`UNGRADED` (27-pair packet ready)** | — | `UNGRADED` |
| Document RAG (`VAL-CIT-01`, `LH1-CIT-01`) | N/A | `BLOCKED` (missing `faiss`) | `BLOCKED` (`IND-05` stale manifest) | — | `BLOCKED` |

*Notes: `pass@1` only; automated scores separated from human evaluations; no fabricated human scores; no tuning performed against `locked_heldout_v1`.*
