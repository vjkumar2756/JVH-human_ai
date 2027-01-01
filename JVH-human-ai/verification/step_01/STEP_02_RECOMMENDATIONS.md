# Step 02 Recommendations (Evidence-Based for `qwen3:1.7b`)

1. **Fix `S01-GAP-01` (Personal Recall Routing + Capability Prompt):** Route `"what do you remember about me"` / `"what is my favorite ..."` / `"where do I study"` to a dedicated `memory_recall` context mode, and stop listing `"cross-session memory"` inside the system prompt when the turn contains explicit user-stated facts in `history` or `memory.db`.
2. **Fix `S01-GAP-02` (`RetrieveFn` Contract + `IND-05` Re-Index):** Unify `RetrieveFn` signature/chunk schema between `rag.py`, `jvh/pipeline.py`, and `jvh/reasoning.py`, then re-index cached real books with clean extraction so real PDF RAG works reliably end-to-end.
3. **Keep `think=False` Default:** Measured hardware probes proved `think=False` is **`5.6×` faster** on greetings (`718 ms` vs `4,305 ms`) and **`1.7–2.0×` faster** on explanations/code (`4.1–5.8 s` vs `8.5–8.7 s`) with **`6.1–6.8 GiB` RAM free**.
4. **Implement Day 6 P0 Lightweight Trio:**
   - `DAY6-ASSUMPTION-001` (`ClaimRecord`)
   - `DAY6-FRICTION-001` (wire `detect_strategy_rejection()` + cross-turn overlap)
   - `DAY6-FEEDBACK-001` (opt-in `FeedbackEvent` JSONL queue)
5. **Expose `tokens_per_second` in `ConversationResponse.metrics`** (`S01-GAP-07`) and close leaked SQLite connections in test fixtures (`S01-GAP-05`) so full `tests/` discovery is `460/460` green.
6. **Do NOT fine-tune yet:** Base `qwen3:1.7b` still needs clean routing/RAG wiring first, and `datasets/reviewed/` has `0` human-approved rows.
