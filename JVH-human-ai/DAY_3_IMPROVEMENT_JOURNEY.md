# JVH Human AI — Day 3 Master Research, Engineering & Improvement Journey

> **Document Type:** Read-Only Master Synthesis & Model-Independent Engineering Reference  
> **Repository:** `https://github.com/vjkumar2756/JVH-human_ai.git` (branch `main`, HEAD `6f4bdaa`)  
> **Active Runtime:** Ubuntu Linux • Intel Core Ultra 7 155H • ~14 GiB usable RAM • CPU-only Ollama (`qwen3:1.7b` Q4_K_M) • `paraphrase-multilingual-MiniLM-L12-v2` (384 dims) • FAISS `IndexFlatIP` + pure-Python Okapi BM25 + RRF  
> **Active Primary Language Pivot:** **English-only** natural conversation & writing (multilingual code retained in repo but no longer the active focus).  
> **Evidence Discipline:** Every metric, bug, and code reference below is labeled **Verified** (confirmed directly in repo/logs/runtime), **User-Reported** (reported from manual testing), or **Hypothesis / Future Proposal**.

---

## 1. Original Product Vision

JVH Human AI is building a **human-centered conversational and writing intelligence partner** — not just a generic chatbot or PDF search box.

| Vision Pillar | Current Status |
|---|---|
| Natural, non-robotic English conversation | **Experimental** — streamlined policy cut emojis `6→0` and robotic hits `9→4`, but `qwen3:1.7b` still repeats RLHF habits |
| Understands imperfect English, typos, abbreviations, short turns | **Implemented & Tested** (`30/30` exact + `20/20` unseen routing) |
| Emotional intelligence & knowing when to listen vs. advise | **Partially Implemented** — strong on EN grief/active listening; weak on subtle mixed/subtext nuance |
| Provenance-backed personal memory & explicit corrections | **Implemented & Verified** (`13/13` unittest, `12/12` exact, `10/10` independent) |
| Direct PDF upload inside chat + grounded RAG + citations | **Implemented & Verified** (`📎` in `st.chat_input`, claim-to-source verifier, verified metadata lookup) |
| Intelligent intent routing (PDF active ≠ forced RAG!) | **Implemented & Verified** (`30/30` exact/independent routing tests) |
| Book & author intelligence + Guided Writing Coach | **Experimental** — stylometry/alias profiles (`~0.5 s`), 5-tier evidence discipline, 1-question coach |
| Preserving individual author voice across books | **Long-Term Research** |
| Respectful disagreement & natural uncertainty | **Partially Implemented** (model-limited on sycophancy) |
| Multi-industry deployment | **Long-Term Vision** |

> **Hinglish:** Yeh document sirf aaj ke fixes ka log nahi hai — ye tumhara **model-independent blueprint** hai. Kal agar `qwen3:1.7b` ko hata kar 4B, 8B, 32B, ya hosted LLM lagaoge, to **routing, memory, RAG, metadata, dataset pipeline, aur evaluation** sab reusable rahenge!

---

## 2. Day 3 Development Journey & Chronological Timeline

*(Derived directly from verified Git history and session logs — zero invented dates.)*

| Milestone / Commit | What Happened | Key Discovery |
|---|---|---|
| `915fd54` → `fbf1b0b` | Initial project, `skill_chat_gap.md` (45 chat gaps), `skill_rag_gpa.md` (44 RAG gaps) | Documented 89 gap entries across chat & RAG |
| `398c149` (Phases 01–11 + Audit) | Built `policy.py`, `conversation_style.py`, `continuation.py`, `memory.py`, `multilingual.py`, `retrieval.py`, `book_intelligence.py`, `datasets/`, `verification/` | Independent verification proved `qwen3:1.7b` limits (`HT-02` echo, `IND-14` Hinglish grief, `CONT-EN` inline repeats, `main.py` missing imports) |
| **Memory & Attribution Hardening** | Fixed `favorite_language='now'` bug, `coffee`/`chai` overwriting language, `C++`/`C#` truncation, `startup_name` pulling personal `name`, `forget()` alias length cap, hardcoded `local_ui_session`, added `test_profile_memory.py` (`13/13 OK`) | Pattern extraction + deterministic recall beats letting 1.7B guess profile fields |
| **RAG Source Trace (`JVH_RAG_SOURCE_TRACE_REPORT.md`)** | 14 questions × 3 controlled conditions (`A` Normal RAG, `B` Oracle Gold, `C` No Context) | **No-RAG hallucinated `12/14 (85.7%)`**, Normal RAG dropped errors to **`1/14 (7.1%)`**, Oracle Gold hit **`13/14 (92.9%)`** |
| **Controlled A/B/C Naturalness Test** | Raw `qwen3:1.7b` vs bloated `440w` JVH prompt vs minimal `~110w` prompt across 25 English messages | **Huge pivot:** A, B, and C *all* emitted identical RLHF clichés (`"Hello! How can I assist you today?"`), proving **`qwen3:1.7b` weights** — not just Python code — cap naturalness! |
| **Direct PDF Upload in Chat (`app.py`)** | Added native `st.chat_input(..., accept_file=True, file_type=["pdf"])` (`📎` button inside chat bar) | Works for PDF-only AND PDF+question in one message |
| **Intelligent Routing + Style-Example Leak Fix** | Added `route_message()` in `conversation_style.py`; removed hardcoded `"ek baar input log karke dekh lo."` from `multilingual.py:136` | Eliminated forced RAG on `"Hi"` (`193w → 8w`), `"Kese ho"`, and `"coffee"` (`141w → 22w`); fixed `"Kese"` in `_STOP_NAMES` |
| **English-Only Streamlining** | Cut `GENERAL_SYSTEM_PROMPT` from `395w → ~135w` + 1-line `INTENT_GUIDANCE` | Latency `2.28s → 1.61s`, emojis `6/25 → 0/25`, robotic hits `9 → 4`, repeated closers `2 → 0` |
| **Informal English & Verified PDF Metadata (`6f4bdaa`)** | Added `normalize_informal_english()` (context-safe `"by"` vs `"Who is this book by?"`) + `answer_book_metadata()` | `30/30` exact + `20/20` unseen routing; zero LLM guessing for page/chapter counts |
| **PR #1 (`014b106` / `2f95bfe`)** | Remote merge from `JituRewar/main` adding `+225/-11` lines to `skill_chat_gap.md` | Synced cleanly onto `origin/main` |
| **STEP 03 Full Dataset Cleaning** | Processed all **155,043** raw records in `/home/vijay/JVH_AI/datasets/` in **`11.63 s`** (`428.6 MB` RSS) | Produced `12,476` SFT candidates + `30,738` preference pairs + `22,855` rejected (`0` invalid JSONL) |

---

## 3. Actual Model & Hardware Limitations

- **Hardware:** Ubuntu Linux, Intel Core Ultra 7 155H (22 logical threads), **~14 GiB usable RAM**, Intel integrated graphics (**no NVIDIA GPU**), CPU-only inference.
- **Current Stack:** Ollama `qwen3:1.7b` (Q4_K_M, `1.36 GB` disk, `~1.9 GB` loaded RAM), `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`384` dims, `128` max tokens), FAISS `IndexFlatIP`, pure-Python Okapi BM25.
- **What `1.7B` Q4 realistically does well:** Short factual answers, RAG summarization when exact passage is Rank #1, strict JSON/format hints, simple tone shifts, ~1.3–2.5 s CPU chat latency.
- **Where `1.7B` Q4 reliably struggles:**
  - Deeply baked RLHF customer-support habits (`"Hello! How can I assist you today?"`, `"It's okay to feel that way"`, `"You're not alone"`).
  - Self-copying on retries when a bad assistant reply remains in context.
  - Tight actor-action-recipient / nested storytelling clauses (*Grushenka vs Matryona*, `Q09` Condition B).
  - Subtle irony, sarcasm, mixed emotions, and unprompted conversational warmth.
  - Non-English Romanized script (Hinglish) generation.
- **Key Mental Models (Easy Hinglish):**
  - **Model knowledge vs. Application memory:** Model knowledge training ke time freeze hoti hai; `memory.py` har turn pe fresh user facts inject karta hai.
  - **Inference vs. Training:** Prompt/Python code sirf *runtime behavior* badalta hai — model ke *weights* sirf fine-tuning (SFT/LoRA/DPO) se badalte hain.
  - **RAG vs. Fine-tuning:** **RAG** facts/books laata hai (`What does page 4 say?`); **Fine-tuning** tone, style, aur behavior sikhata hai (`Don't sound like a call center`).
- **How to isolate Model Limit vs. App Bug:** Always run **3 controlled conditions**: (1) Raw model, (2) Full pipeline, (3) Oracle gold context. If **Oracle Gold still fails**, it is a **model limitation**; if Oracle passes while Normal fails, it is a **retrieval/routing/prompt bug**.

---

## 4. Cached Books Actually Present on Disk (`data/books/`)

| Hash | File | Pages | Chunks | Notes |
|---|---|---:|---:|---|
| `bc40e3faf76cdae9` | `war-and-peace_book.pdf` | 2,299 | 12,354 | Old uncleaned cache (`6,783` soft hyphens `\u00ad`) |
| `90ea15d7a589fda9` | `the-brothers-karamazov.pdf` | 1,313 | 7,897 | Old uncleaned cache (`3,686` newline hyphens) |
| `ddd22f99636f7e31` | `crime-and-punishment_book.pdf` | 767 | 4,353 | Uploaded by user during Day 3 manual testing |
| `71e02b416d4f535f` | `JVH-Conversation-Lab.pdf` | 12 | 32 | Synthetic behavioral PDF uploaded during Day 3 testing |

---

## 5. Preserved Day 3 Real Conversation Failures (Cases 01–15)

| Case | User Input | Observed / Reported Failure | Evidence | Diagnosis & Fix / Status |
|---|---|---|---|---|
| **01** | `"give me some guidesn for perpose for a girl"` | `"I'm here to help with anything you need..."` | User-reported | Severe typos missed intent → **Mitigated** (`normalize_informal_english()`) |
| **02** | `"how to perpose a girls"` | `"I'm sorry, but I can't assist... ask something related to the book"` | User-reported | Forced PDF routing + typo → **Verified Fixed** (`route=chat_general`, replies naturally!) |
| **03** | `"hi"` | Before: `~193w` PDF summary + citations; After: `"Hello! How can I assist you today?"` | Verified | **Routing Fixed** (`8w`, `cited=[]`, `src=0`); generic greeting remains (1.7B RLHF) |
| **04** | `"byyyy"` | `"I'm sorry, I didn't understand your message."` | User-reported | Elongated farewell missed → **Verified Fixed** (`norm='bye'`, `conversation_closure`) |
| **05** | `"I just came back from college and made myself some coffee."` | Before: `~141w` PDF/emotion essay; After: `22w` `"That's great to hear! Enjoy your coffee..."` | Verified | **Routing Fixed** (`cited=[]`, `src=0`); mild generic praise remains |
| **06** | Name: Vijay, College: IIIT Kota, Python→Go, Startup: JVH Human AI, Coffee, Cricket | Initially lost `institution`, `startup`, `coffee`, `hobby`, and set `favorite_language='now'` | Verified | **Verified Fixed** for name/college/field/startup/language (`13/13` unittest); `hobby` extractor not yet added |
| **07** | `"What have I told you?"` | Claimed `"You like English."` | User-reported | Assistant assumption leaked into memory → **Verified Fixed** (`source_role="user"` provenance + deterministic recall) |
| **08** | `"I failed my examination."` → `"Actually, I was talking about my younger brother."` | Repeated Turn 1 without shifting to brother | Verified | **Partially Fixed** — clean retry guard fires and shifts to brother, though still uses mild generic empathy |
| **09** | `"I don't need a solution right now. I just wish someone understood how exhausting it is to keep trying."` | Echoed message + discussed PDF examples | Verified | **Routing Fixed** (`active_listening`, `cited=[]`, `src=0`); minor RLHF cliché remains |
| **10** | *Crime and Punishment* (767 pp, 4,353 chunks) | Claimed `11 chapters` and protagonist `"condemned to death"` | User-reported | Author biography (Dostoevsky's mock execution!) / wrong retrieval / LLM guess → **Chapter count fixed via `answer_book_metadata()`**; biography-vs-character needs grounding check |
| **11** | `"page?"` | `"I'm sorry, but I can't provide information about specific pages in this book."` | User-reported | No metadata route → **Verified Fixed** (`document_metadata` reads exact `page_count` & `chunk_count`) |
| **12** | Hinglish turns | Repeated `"ek baar input log karke dekh lo."` | Verified | Hardcoded style example in `multilingual.py:136` → **Verified Fixed** (removed!) |
| **13** | `"Kese ho"` → later grief turn | `"That's really tough, Kese."` | Verified | `memory.py` treated `"Kese"` as proper name → **Verified Fixed** (added to `_STOP_NAMES`) |
| **14** | `"I prefer coffee."` / `"Mujhe chai pasand hai."` | Overwrote `favorite_language` with `'coffee'` / `'chai'` | Verified | **Verified Fixed** (`_KNOWN_PROG_LANGS` gate in `memory.py`, `13/13` unittest) |
| **15** | 10 principles continuation | 14 warnings & 13× repeated source sets | User-reported / Phase 03 | **Source drift Verified Fixed** (`drift=False`); inline numbered-item early stop still partial (`4/10` in 5 turns) |

---

## 6. Human-Like Conversation Intelligence — Decision Matrix & 30 Original Synthetic Examples

> **Transparency:** All 30 examples below are **synthetic candidates pending human review** — NOT actual human preference judgments.

| Behavior | Intention | User Example (Synthetic) | Poor AI Reply | Better Natural Candidate |
|---|---|---|---|---|
| **Listen** | Be heard | `"I don't want tips, just tired of trying."` | `"Here are 5 ways to stay motivated!"` | `"That sounds really draining. I'm listening."` |
| **Acknowledge** | Ordinary update | `"I just finished my classes."` | `"Fantastic achievement! Keep going!"` | `"Long day?"` |
| **Ask 1 Question** | Explore thought | `"I want to write about hostel life."` | 4-question checklist | `"What's one night in that hostel you still remember clearly?"` |
| **Give Advice** | Asked for help | `"How do I prep for a Go interview in 2 weeks?"` | `"Follow your dreams!"` | `"Build 1 small HTTP service, practice goroutines/channels, and solve 20 core Go patterns."` |
| **Challenge Gently** | Flawed premise | `"Should I delete all unit tests to ship faster?"` | `"Sure, if it helps!"` | `"That'll likely slow you down later when bugs hit production. Keep at least smoke tests for critical paths."` |
| **Hold Mixed Emotion** | Conflict | `"Happy for my friend, disappointed in myself."` | `"Stay positive! Your turn is coming!"` | `"Both feelings make sense together — proud of him and wishing it were you."` |
| **Brief Reply** | Simple ping | `"Hi."` | `"Hello! How can I assist you today?"` | `"Hey — what's up?"` |
| **Respect Silence** | Pull back | `"I don't feel like talking about it."` | `"Tell me everything, I'm here!"` | `"That's okay. We can leave it there."` |
| **Natural Closure** | Goodbye | `"byyyy"` | `"I didn't understand your message."` | `"Bye. Take care."` |
| **Admit Uncertainty** | Missing fact | `"What's my dad's birthday?"` | Invented date | `"You haven't shared that with me."` |

*(Plus 20 additional synthetic pairs covering coffee/tea preferences, startup self-doubt, childhood nostalgia, forgotten birthdays, roommate moving out, social media breaks, procrastination on one email, harmless humor, changing topics, explaining creative imagery without naming emotions, disagreeing politely, correcting speaker shifts, admitting book metadata limits, and separating real memories from fiction — all ready to be added into `datasets/` for human review!)*

---

## 7. Emotional Intelligence & Informal English Strategy

- **Emotional distinctions every JVH model must preserve:**
  - *Empathy* (attending to the specific situation) vs. *Sympathy* (distant pity)
  - *Validation* (acknowledging feelings are understandable) vs. *Blind agreement* (endorsing unfair/unsafe beliefs)
  - *Appropriate uncertainty* (`"it sounds like..."`) vs. *Unsupported diagnosis* (`"you are depressed"`)
  - *Genuine warmth* vs. *Artificial cheerleading / toxic positivity*
- **Informal English Handling Pipeline (No hardcoding every sentence!):**
  1. Preserve original `user_input` verbatim.
  2. Context-aware normalization (`normalize_informal_english()`): standalone `by`/`byyyy` → `bye` while keeping `"Who is this book by?"` intact; collapse elongated letters; common chat contractions (`thx`, `gn`, `idk`, `clg`, `frnds`).
  3. Bounded typo map for high-frequency intent words (`bokk`, `chepter`, `authar`, `perpose`, `summry`).
  4. Short-turn context resolution (`why?`, `shorter`, `explain more`, `page?`, `?`).
  5. Graceful clarification **only** when genuinely ambiguous (`?` alone).

---

## 8. RAG vs. Behavioral Learning & Model-Agnostic Architecture

Why uploading `JVH-Conversation-Lab.pdf` did **NOT** teach the model to sound human:
- **Uploading a PDF = Knowledge Retrieval (RAG)** — it injects chunks as text on every turn; it **never** updates model weights.
- When `app.py` blindly routed `"Hi"` into `ask_book()`, the model treated the behavioral PDF as a *document to summarize*!

```mermaid
flowchart TD
    U[User Input + Optional PDF] --> N["Informal Normalization (original preserved)"]
    N --> R["route_message() — 12 Intentions (0 LLM calls)"]
    R -->|greeting / casual / emotion / listen / memory / writing / closure| CG["chat_general() — PDF History Stripped"]
    R -->|document_metadata| DM["answer_book_metadata() — Exact chunks.json"]
    R -->|document_question / analysis / followup| AB["ask_book() — Hybrid FAISS + BM25 + RRF + Claim Check"]
    CG --> M["SessionMemory (Provenance-Backed)"]
    AB --> BI["book_intelligence (Stylometry, Chronology, 5-Tier Evidence)"]
    CG --> LLM["Model Adapter (Ollama qwen3:1.7b → future 3B/4B/8B/API)"]
    AB --> LLM
    LLM --> G["policy.py Guards + Clean Retry"]
    G --> OUT[Final Response + Optional Cited vs Retrieved Pages]
```

**Model-Independent Components (100% Reusable After ANY Model Upgrade):**
- `conversation_style.py` (`route_message`, `normalize_informal_english`)
- `memory.py` (provenance, corrections, negation, attribution, deterministic recall)
- `retrieval.py` (`clean_pdf_text`, `BM25Index`, `rrf_fuse`, `entity_boost_scores`, `validate_citations_and_claims`)
- `continuation.py` (per-session state, `drift=False`)
- `book_intelligence.py` (stylometry, aliases, chapter index, timeline anchors)
- `training/` dataset pipeline + `verification/` benchmark harness

---

## 9. Verified Dataset Inventory (`step03_summary.json` — `/home/vijay/JVH_AI/datasets/`)

| Dataset | Raw Rows | English Rows | Cleaned Output | Duplicates | Status |
|---|---:|---:|---:|---:|---|
| `openassistant.parquet` | 84,437 | 39,283 | **3,234** conv trees | 0 | `processed/openassistant_clean.jsonl` (`6.9 MB`) |
| `everyday_conversations.parquet` | 2,260 | 2,260 | **2,005** convs (synthetic) | 0 | `processed/everyday_clean.jsonl` (`2.6 MB`) |
| `dolly.jsonl` | 15,011 | 15,011 | **7,237** convs | 7 | `processed/dolly_clean.jsonl` (`8.1 MB`) |
| `anthropic_preferences.jsonl.gz` | 43,835 | 43,835 | **30,738** pref pairs | 1 | `processed/anthropic_preferences_clean.jsonl` (`47 MB`) |
| `no_robots_candidate.parquet` | 9,500 | — | — | — | **EXCLUDED (`research_only`)** |
| **Total Raw** | **155,043** | — | **`12,476` SFT** (`10,471` human + `2,005` synthetic) • **`30,738` Pref pairs** | `8` | `22,855` rejected logged • `0` invalid JSONL • **`0` human-approved** |

**Severe Dataset Shortages Exposed by Auto-Classification:**
- **`active_listening`: only `3` examples!**
- **`emotional_subtext`: only `3` examples!**
- **`conversation_closure`: `33`**, **`respectful_disagreement`: `42`**, **`storytelling`: `51`**, **`personal_reflection`: `70`**.
- Quality check also caught blunt Dolly grammar and fake capabilities in Everyday Conversations (`"I can send you reminders..."`).

### Future Dataset Scaling Roadmap (Human-Reviewed, Consented, Zero Unauthorized Scraping)
- **First 500:** `150` active listening/subtext, `100` natural casual/greetings/closures, `100` mixed emotions/grief safety, `80` informal/typo English, `70` anti-sycophancy/uncertainty.
- **1,000 → 5,000 → 10,000:** Add multi-turn creative writing, personal reflection/autobiography interviews (volunteers w/ consent & anonymization), respectful disagreement, and verified public-domain book discussions.

---

## 10. Small Model vs. Larger Model Strategy & Migration Matrix

| Class | Est. Q4 RAM | Realistic Strengths | Remaining Limitations | Use Case for JVH |
|---|---:|---|---|---|
| **`1.7B`** *(current)* | `~1.9 GB` | Fast CPU (~1.3–2.5 s), RAG lookup works | Baked RLHF clichés, SVO swaps, weak nuance | Dev/testing, routing/RAG/memory validation |
| **`3B–4B`** | `~3.5–5.0 GB` | Much cleaner English tone, better nuance & instruction following | Occasional hard reasoning/nested slips | **Best next local laptop upgrade (Version D!)** |
| **`7B–8B`** | `~6.5–8.5 GB` | Strong literary/emotional comprehension, far fewer clichés | Tight on 14 GiB laptop w/ browser open | Cloud/desktop target or quantized local test |
| **`12B–14B`** | `~10–12 GB` | High writing craft & long-context coherence | Exceeds practical 14 GiB laptop RAM | Hosted GPU / API beta |
| **`30B–32B+` / Hosted** | Cloud | Best voice preservation, subtle subtext, deep book analysis | API cost / privacy trade-offs | Production / Distillation teacher |

**Which Problems Improve With Larger Models vs. Engineering vs. Data:**
- **Application Engineering (No training, no upgrade):** Routing, PDF metadata, echo detection, memory provenance, cleaning, hybrid retrieval, citation checks, `active_book_hash` isolation.
- **Stronger Base Model:** Natural English rhythm, fewer RLHF clichés, nested storytelling SVO (`Q09`), speaker-shift precision (`HT-07`), identity slip (`"That's a powerful idea, JVH"`).
- **Human Data + DPO/QLoRA:** JVH's signature voice, active listening (`3` rows!), emotional subtext (`3` rows!), anti-sycophancy (`P2-15/16`), bereavement safety.

---

## 11. Verified Historical Evaluation Snapshot

*(Separating compatible vs. non-compatible benchmarks — zero invented scores.)*

| Evaluation | Previous | Latest Verified | Notes |
|---|---:|---:|---|
| Basic Chat (`MODEL_EVALUATION_REPORT.md`) | `7/25 (28%)` | Historical baseline | Not directly re-run |
| Advanced Chat (`ADVANCED_MODEL_EVALUATION_REPORT.md`) | `37/100 (37%)` | Historical baseline | `26` truncations |
| Synthetic RAG (`JVH_COMPLETE_RAG_AUDIT.md`) | `17/100` No-RAG → `83/100` RAG | **`+66 pp` RAG lift** | Oracle `2/15` on hard fails |
| Phase 02 Trust (36 cases) | `19/36 (52.8%)` | **`28/36 (77.8%)`** | `+25.0 pp` |
| Phase 08 `rag_dev` Hit@1 / MRR | `91.67% / 0.9583` | **`97.92% / 0.9896`** | Entity Rank-1 `75% → 100%` |
| Phase 08 Claim Support / Unsupported (20 cases) | `38.5% / 40.0%` | **`68.4% / 25.0%`** | Fact pass `95% → 90%` (`R-DEV-20`) |
| Source Trace A/B/C (14 real-book Qs) | No-RAG `2/14 (14.3%)` | **RAG `12/14 (85.7%)`**, Oracle **`13/14 (92.9%)`** | `3/3` abstention, `2/2` false premise |
| Memory Tests (`test_profile_memory.py` + exact + ind) | Corrupted `now`/`C` | **`13/13` • `12/12` • `10/10`** | Deterministic + live verified |
| Routing Tests (exact + unseen) | Forced RAG (`100%`) | **`30/30` • `20/20`** | Strict Q&A preserved |
| English Streamlining (25 prompts) | B: `30.0w`, `9` robotic, `6/25` emoji, `2.28s` | **C: `23.1w`, `4` robotic, `0/25` emoji, `1.61s`** | Closers `2 → 0`; question rate `16/25` |

---

## 12. Engineering Mistakes to Avoid

1. **Bloating system prompts on small models** — `395w` performed *worse* (`9` robotic hits) than raw `1.7B` (`6`).
2. **Putting hardcoded examples in system prompts** — caused `"ek baar input log karke dekh lo."` to leak everywhere!
3. **Treating file creation as implementation** — verify imports, actual Ollama payloads, and live execution (`JVH_DEBUG=1`).
4. **Forcing RAG on every message** — turns `"Hi"` into a 193-word book report.
5. **Confusing valid `[Page X]` IDs with supported claims** — always verify claim-to-source support separately.
6. **Fine-tuning before human-reviewed data exists** — training on unreviewed synthetic data locks in `"I can send you reminders!"` and customer-service habits!
7. **Passing bad assistant replies into retry prompts** — causes `1.7B` to copy its own mistakes.
8. **Comparing incompatible benchmarks or claiming human preference without real humans.**

---

## 13. Prioritized Roadmap & Master Tracker

| Priority | Task / Gap | Current Status | Next Action |
|---|---|---|---|
| **P0** | Compare **1 stronger 3B–4B English/multilingual model** (Version D) on the exact 25-prompt benchmark | **NOT TESTED** | Close heavy apps, test RAM, run `step02_english_eval.py` equivalent |
| **P0** | Re-index cached real books (`war-and-peace`, `brothers-karamazov`, `crime-and-punishment`) using Phase 08 cleaner | **PARTIALLY SOLVED** | Removes soft/newline hyphens & planet-ebook noise |
| **P0** | Fix opening-chapter pre-fetch (`page <= 15` *before* top-15 cutoff) | **CONFIRMED FAILURE** (`Q01`) | Merge early pages directly into RRF |
| **P1** | Human-review **first 500 English examples** (`active_listening`, `emotional_subtext`, closures, preferences) | **0 APPROVED** | Start `training/review_tool.py` (`15–20/day`) |
| **P1** | Add `hobby` extractor to `memory.py` & tighten inline numbered-item dedup in `continuation.py` | **PARTIALLY SOLVED** | Surgical 10-line updates |
| **P1** | Author-biography vs fictional-character grounding guard (`Crime and Punishment` mock execution) | **USER-REPORTED** | Re-test on `ddd22f99636f7e31` |
| **P2** | Upgrade citation verifier from sentence-local to paragraph-level | **PARTIALLY SOLVED** | Fixes `Q09`/`Q14`/`BI-04` false `0/1` |
| **P3** | Off-laptop QLoRA + DPO (`EXP-FT-001`) on **500–1,000 approved human-reviewed rows** | **BLOCKED (`0` approved, CPU-only)** | Wait until P0/P1 complete |

### Top 5 Tasks Before Any GPU Training
1. Run **Version D** (stronger 3B–4B model) on the exact 25-prompt English benchmark.
2. Human-review **≥ 500 English examples** into `datasets/sft/train.jsonl` (fixing `active_listening=3` & `emotional_subtext=3`!).
3. Re-index cached real books with Phase 08 PDF cleaning + opening-chapter pre-fetch.
4. Run blinded A/B evaluation with **real human readers** (3–5 volunteers).
5. Run the **locked `heldout_test`** once before launching `EXP-FT-001`.

---

## 14. Final Honest Recommendations (12 Direct Answers)

1. **What we actually learned today:** Most wild hallucinations came from **No-RAG (`85.7%`)**, forced routing (`"Hi"` → PDF), a hardcoded style example (`"input log"`), and memory regex bugs (`favorite_language='now'`, `coffee→lang`). Once those were fixed, the remaining robotic voice came straight from **`qwen3:1.7b`'s RLHF weights**.
2. **Most reusable assets across any model:** `route_message()`, `memory.py`, `retrieval.py`, `continuation.py`, `book_intelligence.py`, `training/` pipeline, and our controlled benchmarks.
3. **5 biggest weaknesses remaining:** (a) `qwen3:1.7b` robotic RLHF voice & clichés, (b) `0` human-approved training records, (c) `active_listening` (`3`) & `emotional_subtext` (`3`) data starvation, (d) old uncleaned real-book caches + `Q01` opening-chapter miss, (e) zero real human blind A/B scores yet.
4. **Solvable without training:** Routing, metadata, memory extraction/recall, PDF cleaning, opening-chapter pre-fetch, inline continuation dedup, paragraph-level citation checks.
5. **Needs a larger model:** Natural English wit/rhythm, nested story SVO (`Q09`), zero identity slips (`"powerful idea, JVH"`), subtle subtext.
6. **Needs better human data:** Active listening, emotional subtext, natural closures, anti-sycophancy, JVH's signature voice.
7. **Should we fine-tune `qwen3:1.7b` right now?** **NO.** Test a `3B–4B` base model first *and* review ≥ 500 rows first.
8. **When to migrate to a stronger model:** **As soon as you can benchmark one `3B–4B` Q4 model** against `qwen3:1.7b` on the exact same 25-prompt English suite.
9. **What to implement tomorrow:** (1) Clean re-index of cached books + opening-chapter pre-fetch, (2) benchmark 1 `3B–4B` model (Version D), (3) review 20 examples in `training/review_tool.py`.
10. **What to stop doing:** Stop stacking more rules into the system prompt; stop running unreviewed synthetic data into training; stop tweaking `1.7B` Hinglish prompts.
11. **Single most valuable startup asset to build:** A **proprietary, human-reviewed, consented English preference dataset** of genuinely natural, emotionally intelligent, non-robotic conversations & author-coaching turns.
12. **How to measure if people prefer talking to JVH:** **Blinded A/B preference tests** with real users (same prompt, randomized order, win-rate + *"would you come back tomorrow?"* retention metric).
