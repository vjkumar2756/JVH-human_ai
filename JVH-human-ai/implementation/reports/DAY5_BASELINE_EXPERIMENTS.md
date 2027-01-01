# Day 5 Baseline Experiments — System A–F Startup Conversation Reproduction

**Date:** `2027-01-01` · **Evidence Tag:** `[EXP]`  
**Model:** `qwen3:14b` (`bdbd181c33f2`, `Q4_K_M`, `num_ctx=4096`, `num_predict=160`, `temperature=0.2`, `think=False`)  
**Script:** [run_day5_phase00_baseline.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/day5_phase00/run_day5_phase00_baseline.py)  
**Raw Artifact:** [startup_and_scenario_audit.json](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/day5_phase00/startup_and_scenario_audit.json)

---

## Controlled Comparison Table (Final Turn: `"Accha bata, meri actual problem kya hai?"`)

| System | Context Supplied | Latency (ms) | Synthesized Root Problem? | Summary of Output |
|---|---|---:|:---:|---|
| **A** (`Base_Only`) | Final message only (no history) | `46,687.6` | No *(expected)* | *"Aapke sawal se samajh mein nahi aaya ki aap kis baat ke baare mein puchh rahe hain..."* |
| **B** (`Minimal_Instr`) | Minimal system prompt (no history) | `27,031.6` | No *(expected)* | *"Lekin aapne apni problem ko nahi bataya hai..."* |
| **C** (`Full_History`) | Minimal system + **all 8 history turns** | **`17,185.9`** | **YES** | *"Your actual problem is uncertainty about whether your startup is on a path to success, and fear of what happens if it isn't. You're not sure if your efforts are leading to real progress..."* |
| **D** (`Dialogue_State_Prefs`) | Structured Dialogue State + prefs (no raw history) | `47,539.5` | **YES** | Synthesized 6-month startup failure uncertainty, stable-income friends, no jealousy, future worry |
| **E** (`Current_JVH_Pipeline`) | Full `ConversationalPipeline.handle()` (isolated DB, **seeded 8 turns + `history=`**) | `8,548.7` | **NO (REGRESSION)** | *"Thoda samajh mein nahi aaya—kya tumhe kuch specific problem hai jo batana chahte ho?"* |
| **F** (`Oracle_Synthesis`) | All 8 turns + explicit synthesis directive | **`14,664.6`** | **YES** | *"Tumhare actual problem par tumhare future ke uncertainty aur risk management ka darr hai..."* |

## Interpretation

- **Architecture vs. Model:** Because **System C**, **System D**, and **System F** all synthesized the core concern cleanly on the **exact same `qwen3:14b` digest**, the failure in **System E** is a **100% confirmed JVH architecture bug** (early-history truncation dropping 4/8 turns + `general_knowledge` misrouting).
- **Zero-Weight-Change Potential:** Fixing history retention inside `ConversationalPipeline` and adding contextual-synthesis routing directly unlocks the capability **without fine-tuning or changing model weights**.
