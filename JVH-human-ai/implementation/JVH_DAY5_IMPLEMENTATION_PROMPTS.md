# JVH Day 5 Implementation Prompts (D5-01 through D5-15)

**Prerequisite:** Read [JVH_DAY5_MASTER_EXECUTION_CONTRACT.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/JVH_DAY5_MASTER_EXECUTION_CONTRACT.md) and [DAY5_PHASE_00_REPORT.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/reports/DAY5_PHASE_00_REPORT.md) before executing any phase. Execute **one phase at a time**, obtain independent review, and do not advance automatically.

- **D5-01 (Runtime Reliability):** Align `MODE_BUDGETS` `num_predict` with `REQUEST_TIMEOUT_S=90.0` on CPU (`RC-05`), fix `test_phase14_writing.py` `sys.modules["ollama"]` isolation, update legacy `tests/test_jvh_pipeline.py:130`, and close minor carry-overs `P23-05/06` and `P24-01`.
- **D5-02 (Deep Conversation Intelligence):** Fix early-history truncation in `ConversationalPipeline` (`RC-01`: keep all relevant turns when well inside `num_ctx=4096`) and route reflective/synthesis queries (*"meri actual problem kya hai?"*) away from `general_knowledge` (`RC-02`). Verify live `qwen3:14b` passes `SC-01_startup_synthesis` with System E matching System C/F.
- **D5-03 (Clarification & Repair):** Implement contradictory-constraint detection (`DAY5-CLMB-003`) and refine the 3-way `Answer / Assume / Clarify` gate (`DAY5-CLMB-001/002/005`).
- **D5-04 (Emotional Intelligence):** Refine multi-turn intensity tracking and anti-loop pacing (`DAY5-ESC-009/011/012/014`). Preserve Phase 11 grief safety window.
- **D5-05 (Social Honesty):** Strengthen accountability recognition and anti-evasion (`DAY5-ELE-007/010`) and stance-stability under pushback (`DAY5-COMBINED-007`).
- **D5-06 (Personalization):** Enforce explicit `current turn > stored preference` precedence (`RC-04` / `SC-05`) and scope/confidence expiration (`DAY5-PREF-004..006`).
- **D5-07 (Language Intelligence):** Localize validator fallback messages to `decision.language` (`RC-06` / `LH1-HI-01`) and add Hinglish-input→English-output evaluation (`DAY5-CMIX-002`).
- **D5-08 (Natural Dialogue):** Unify draft version editing and interrupted-task resumption (`DAY5-MC-002/004`).
- **D5-09 (Authentic Writing):** Fix `"Grammar fix only:"` routing to `grammar_edit` (`RC-03` / `VAL-MPR-01`) so Phase 14's `check_meaning_diff_detailed()` runs automatically; add cliché & rhythm diagnostics (`DAY5-WB-004`, `DAY5-STYLE-001/002`).
- **D5-10 (Writing Collaboration):** Add `user / ai_suggestion / user_edited_ai` provenance flags (`DAY5-CA-002`) and turn-level initiative control (`DAY5-CA-004`).
- **D5-11 (Literary Intelligence):** Re-index `data/books/*` with `jvh/doc_rag.py` (`doc_id` schema, closing `IND-05` live — requires explicit authorization before modifying user indexes) and strengthen nested-storyteller attribution (`DAY5-LQ-003`).
- **D5-12 (Integration & Optimization):** Full regression suite, privacy/security adversarial re-audit, CPU/RAM/swap verification.
- **D5-13 (Final Benchmarking):** Materialize remaining 416 Day 5 eval prompts, run locked `510`-prompt evaluation, and complete blinded human A/B ratings.
- **D5-14 (Training Data Preparation):** Human-review and license-clear `>=500–1,000` original EN-first (+ Hinglish input) examples (strictly zero `CC BY-NC` contamination).
- **D5-15 (Fine-Tuning Readiness):** Formal `GO / NO-GO` decision on GPU-backed QLoRA SFT+DPO only after D5-13 and D5-14 gates pass.
