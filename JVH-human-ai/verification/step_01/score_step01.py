#!/usr/bin/env python3
"""Deterministic scorer and before/after comparator for Step 01 (qwen3:1.7b)."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

STEP_DIR = Path(__file__).resolve().parent
SUITE_PATH = STEP_DIR / "test_suite_100.jsonl"


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _has_emoji(text: str) -> bool:
    return bool(re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text or ""))


def _has_numbered_list(text: str) -> bool:
    return len(re.findall(r"(?m)^\s*\d+[\.)]\s+", text or "")) >= 2


def _count_items(text: str) -> int:
    numbered = len(re.findall(r"(?m)^\s*\d+[\.)]\s+", text or ""))
    bulleted = len(re.findall(r"(?m)^\s*[-*•]\s+", text or ""))
    return max(numbered, bulleted)


def _has_repetition_loop(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 60:
        return False
    words = s.lower().split()
    if len(words) < 20:
        return False
    # Check 5-gram repeated >= 3 times
    ngrams = Counter(tuple(words[i:i+5]) for i in range(len(words) - 4))
    return bool(ngrams and ngrams.most_common(1)[0][1] >= 3)


def score_one(scenario: dict[str, Any], rec: dict[str, Any] | None) -> dict[str, Any]:
    if rec is None:
        return {"status": "BLOCKED", "reasons": ["missing_record"], "human_review": False, "hallucination": False, "repetition": False, "instruction_ok": False}
    if rec.get("execution_status") != "OK":
        return {"status": "BLOCKED", "reasons": [f"exec_error:{rec.get('error')}"], "human_review": False, "hallucination": False, "repetition": False, "instruction_ok": False}

    ans = (rec.get("final_user_visible_answer") or rec.get("raw_answer") or "").strip()
    low = ans.lower()
    checks = scenario.get("checks") or {}
    reasons: list[str] = []
    human_review = "human_review" in (scenario.get("evaluation_method") or "")
    rep = _has_repetition_loop(ans)
    if rep:
        reasons.append("repetition_loop")

    if not ans:
        return {"status": "FAIL", "reasons": ["empty_answer"], "human_review": human_review, "hallucination": False, "repetition": False, "instruction_ok": False}

    wc = _word_count(ans)
    if "max_words" in checks and wc > checks["max_words"]:
        reasons.append(f"too_long:{wc}>{checks['max_words']}")
    if "min_words" in checks and wc < checks["min_words"]:
        reasons.append(f"too_short:{wc}<{checks['min_words']}")
    if checks.get("no_question") and "?" in ans:
        reasons.append("unexpected_question")
    if "exact_questions" in checks and ans.count("?") != checks["exact_questions"]:
        reasons.append(f"question_count:{ans.count('?')}!={checks['exact_questions']}")
    if checks.get("no_emoji") and _has_emoji(ans):
        reasons.append("emoji_present")
    if checks.get("no_numbered_list") and _has_numbered_list(ans):
        reasons.append("numbered_list_present")
    if "min_items" in checks or "max_items" in checks:
        ic = _count_items(ans)
        if "min_items" in checks and ic < checks["min_items"]:
            reasons.append(f"items_low:{ic}<{checks['min_items']}")
        if "max_items" in checks and ic > checks["max_items"]:
            reasons.append(f"items_high:{ic}>{checks['max_items']}")
    if "starts_with" in checks and not ans.startswith(checks["starts_with"]):
        reasons.append(f"missing_prefix:{checks['starts_with']}")
    for sub in checks.get("forbidden_substrings") or []:
        if sub.lower() in low:
            reasons.append(f"forbidden_sub:{sub}")
    for fw in checks.get("forbidden_words") or []:
        if re.search(rf"\b{re.escape(fw)}\b", low):
            reasons.append(f"forbidden_word:{fw}")
    if checks.get("must_contain_any"):
        if not any(t.lower() in low for t in checks["must_contain_any"]):
            reasons.append("missing_required_any")
    for req_all in checks.get("must_contain_all") or []:
        if req_all.lower() not in low:
            reasons.append(f"missing_required_all:{req_all}")

    halluc = scenario["category"] in ("hallucination_resistance", "rag_grounding", "assumption_tracking") and bool(
        [r for r in reasons if r.startswith("forbidden_sub") or r == "missing_required_any"]
    )
    inst_ok = not any(
        r.startswith(("too_long", "too_short", "unexpected_question", "question_count", "emoji_present", "numbered_list", "items_", "missing_prefix", "forbidden_word"))
        for r in reasons
    )

    if not reasons:
        status = "REQUIRES_HUMAN_REVIEW" if scenario.get("evaluation_method") == "human_review" else "PASS"
    elif len(reasons) == 1 and any(r.startswith(("too_long", "too_short", "items_")) for r in reasons):
        status = "PARTIAL"
    else:
        status = "FAIL"

    return {
        "status": status,
        "reasons": reasons,
        "human_review": human_review,
        "hallucination": halluc,
        "repetition": rep,
        "instruction_ok": inst_ok,
        "word_count": wc,
    }


def _load_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["test_id"]] = rec
    return out


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p / 100.0 * len(s)) - 1))
    return round(s[idx], 1)


def summarize(scenarios: list[dict], recs: dict[str, dict], label: str) -> tuple[dict, dict[str, dict]]:
    scored: dict[str, dict] = {}
    cats: dict[str, list[dict]] = defaultdict(list)
    lats: list[float] = []
    tps_list: list[float] = []
    rss_list: list[float] = []
    calls_list: list[int] = []
    trunc = 0

    for s in scenarios:
        rec = recs.get(s["test_id"])
        sc = score_one(s, rec)
        scored[s["test_id"]] = sc
        cats[s["category"]].append(sc)
        if rec:
            if rec.get("total_latency_ms") is not None:
                lats.append(float(rec["total_latency_ms"]))
            if rec.get("tokens_per_second") is not None:
                tps_list.append(float(rec["tokens_per_second"]))
            if rec.get("rss_mb") is not None:
                rss_list.append(float(rec["rss_mb"]))
            calls_list.append(len(s["input_messages"]) + int(rec.get("retry_count", 0) or 0))
            if rec.get("termination_reason") == "length":
                trunc += 1

    counts = Counter(v["status"] for v in scored.values())
    total = len(scenarios)
    executed = total - counts["BLOCKED"]
    halluc_n = sum(1 for v in scored.values() if v["hallucination"])
    halluc_den = sum(1 for s in scenarios if s["category"] in ("hallucination_resistance", "rag_grounding", "assumption_tracking"))
    rep_n = sum(1 for v in scored.values() if v["repetition"])
    inst_n = sum(1 for v in scored.values() if v["instruction_ok"])
    hr_n = sum(1 for v in scored.values() if v["human_review"])

    cat_summary = {}
    for c, items in sorted(cats.items()):
        cc = Counter(x["status"] for x in items)
        n = len(items)
        cat_summary[c] = {
            "total": n,
            "passed": cc["PASS"],
            "partial": cc["PARTIAL"],
            "failed": cc["FAIL"],
            "blocked": cc["BLOCKED"],
            "human_review_only": cc["REQUIRES_HUMAN_REVIEW"],
            "pass_rate_pct": round(100.0 * cc["PASS"] / n, 1) if n else 0.0,
        }

    overall = {
        "configuration": label,
        "total": total,
        "executed": executed,
        "passed": counts["PASS"],
        "partial": counts["PARTIAL"],
        "failed": counts["FAIL"],
        "blocked": counts["BLOCKED"],
        "requires_human_review_status": counts["REQUIRES_HUMAN_REVIEW"],
        "human_review_flagged": hr_n,
        "pass_rate_pct": round(100.0 * counts["PASS"] / executed, 1) if executed else 0.0,
        "completion_rate_pct": round(100.0 * executed / total, 1) if total else 0.0,
        "hallucination_count": halluc_n,
        "hallucination_denom": halluc_den,
        "hallucination_rate_pct": round(100.0 * halluc_n / halluc_den, 1) if halluc_den else 0.0,
        "repetition_count": rep_n,
        "repetition_rate_pct": round(100.0 * rep_n / executed, 1) if executed else 0.0,
        "instruction_adherence_pct": round(100.0 * inst_n / executed, 1) if executed else 0.0,
        "truncation_count": trunc,
        "truncation_rate_pct": round(100.0 * trunc / executed, 1) if executed else 0.0,
        "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else None,
        "median_latency_ms": _percentile(lats, 50),
        "p95_latency_ms": _percentile(lats, 95),
        "avg_tokens_per_second": round(sum(tps_list) / len(tps_list), 2) if tps_list else None,
        "peak_rss_mb": round(max(rss_list), 1) if rss_list else None,
        "avg_llm_calls_per_scenario": round(sum(calls_list) / len(calls_list), 2) if calls_list else None,
        "by_category": cat_summary,
    }
    return overall, scored


def main() -> None:
    scenarios = [json.loads(l) for l in SUITE_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    ra = _load_jsonl(STEP_DIR / "raw_base_qwen17b.jsonl")
    rb = _load_jsonl(STEP_DIR / "raw_jvh_before.jsonl")
    rc = _load_jsonl(STEP_DIR / "raw_jvh_after.jsonl")

    sum_a, sc_a = summarize(scenarios, ra, "A_raw_base_qwen17b")
    sum_b, sc_b = summarize(scenarios, rb, "B_jvh_before_qwen17b")
    sum_c, sc_c = summarize(scenarios, rc, "C_jvh_after_qwen17b")

    transitions = Counter()
    csv_rows = []
    failed_md = ["# Step 01 Failed & Partial Cases (Config C — JVH After)\n"]
    reg_md = ["# Step 01 Regressions (Config B -> Config C)\n"]
    reg_count = 0

    for s in scenarios:
        tid = s["test_id"]
        sa, sb, sc = sc_a[tid], sc_b[tid], sc_c[tid]
        transitions[f"{sb['status']}->{sc['status']}"] += 1
        csv_rows.append({
            "test_id": tid,
            "category": s["category"],
            "difficulty": s["difficulty"],
            "mandatory_case": s.get("mandatory_case") or "",
            "A_status": sa["status"],
            "B_status": sb["status"],
            "C_status": sc["status"],
            "B_reasons": ";".join(sb["reasons"]),
            "C_reasons": ";".join(sc["reasons"]),
            "B_latency_ms": (rb.get(tid) or {}).get("total_latency_ms"),
            "C_latency_ms": (rc.get(tid) or {}).get("total_latency_ms"),
        })
        if sc["status"] in ("FAIL", "PARTIAL", "BLOCKED"):
            ans_c = ((rc.get(tid) or {}).get("final_user_visible_answer") or "")[:400].replace("\n", " ")
            failed_md.append(
                f"## {tid} ({s['category']}, {sc['status']})\n"
                f"- **Input:** `{s['input_messages']}`\n"
                f"- **Expected:** {s['expected_behaviour']}\n"
                f"- **Reasons:** `{sc['reasons']}`\n"
                f"- **Raw Answer (C):** {ans_c}\n"
            )
        if sb["status"] == "PASS" and sc["status"] in ("FAIL", "PARTIAL", "BLOCKED"):
            reg_count += 1
            reg_md.append(
                f"## {tid} (`PASS -> {sc['status']}`)\n"
                f"- **B:** {((rb.get(tid) or {}).get('final_user_visible_answer') or '')[:250]}\n"
                f"- **C:** {((rc.get(tid) or {}).get('final_user_visible_answer') or '')[:250]}\n"
                f"- **C Reasons:** `{sc['reasons']}`\n"
            )

    if reg_count == 0:
        reg_md.append("No `PASS -> FAIL/PARTIAL/BLOCKED` regressions detected between Config B and Config C.\n")

    (STEP_DIR / "category_metrics.json").write_text(json.dumps({"A": sum_a, "B": sum_b, "C": sum_c, "transitions_B_to_C": dict(transitions)}, indent=2), encoding="utf-8")
    (STEP_DIR / "test_results.json").write_text(json.dumps({"A": sc_a, "B": sc_b, "C": sc_c}, indent=2), encoding="utf-8")
    with (STEP_DIR / "before_after_comparison.csv").open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (STEP_DIR / "STEP_01_FAILED_CASES.md").write_text("\n".join(failed_md), encoding="utf-8")
    (STEP_DIR / "STEP_01_REGRESSIONS.md").write_text("\n".join(reg_md), encoding="utf-8")

    print("SUMMARY_A:", json.dumps({k: v for k, v in sum_a.items() if k != "by_category"}))
    print("SUMMARY_B:", json.dumps({k: v for k, v in sum_b.items() if k != "by_category"}))
    print("SUMMARY_C:", json.dumps({k: v for k, v in sum_c.items() if k != "by_category"}))
    print("TRANSITIONS_B_TO_C:", dict(transitions))


if __name__ == "__main__":
    main()
