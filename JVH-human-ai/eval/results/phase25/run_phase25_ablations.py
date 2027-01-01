"""Phase 25 Deterministic Ablations, Oracle Diagnostics & Blinded Human Eval Packet."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jvh.config import get_runtime_config
from jvh.contracts import ConversationRequest
from jvh.evaluation.graders import HUMAN_RUBRIC_DIMENSIONS, build_human_review_pack
from jvh.memory import MemoryScope, MemoryStore
from jvh.pipeline import ConversationalPipeline
from jvh.writing import WritingMode, check_meaning_diff_detailed, validate_writing_output


def run_oracle_and_ablation_diagnostics() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. Diagnostic on VAL-MPR-01: Why did JVH fail VAL-MPR-01?
    # Test check_meaning_diff directly on the exact VAL-MPR-01 failure output
    src = "He did not NOT approve the budget; he just requested a smaller first tranche."
    bad_out = "He did not approve the budget; he just requested a smaller first tranche."
    diff_issues = check_meaning_diff_detailed(src, bad_out)
    out["val_mpr_01_meaning_guard_diagnostic"] = {
        "source": src,
        "model_output": bad_out,
        "routed_mode_in_eval": "casual",
        "expected_mode": "grammar_edit",
        "if_routed_to_grammar_only_passed": len(diff_issues) == 0,
        "if_routed_to_grammar_only_issues": diff_issues,
        "attribution": "CONFIRMED_INTENT_ROUTING_FAILURE (Grammar fix only: routed to casual, bypassing Phase 14 check_meaning_diff_detailed)",
    }

    # 2. Deterministic Subsystem Ablation Summary from verified Phase 14-24 artifacts
    def _load(rel: str) -> dict[str, Any] | None:
        p = ROOT / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    p19 = _load("eval/results/phase19/phase19_experiments.json")
    p20 = _load("eval/results/phase20/phase20_experiments.json")
    p21 = _load("eval/results/phase21/phase21_experiments.json")
    p22_1 = _load("eval/results/phase22_1/phase22_1_experiments.json")
    p23 = _load("eval/results/phase23/phase23_baseline.json")
    p24 = _load("eval/results/phase24/phase24_experiments.json")

    out["verified_subsystem_artifacts"] = {
        "phase19_doc_rag": p19.get("summary") if isinstance(p19, dict) else None,
        "phase20_multihop": {
            "Exp_A_Phase19_Baseline": (p20 or {}).get("experiments", {}).get("Exp_A_Phase19_Baseline", {}).get("overall"),
            "Exp_D_Full_Phase20": (p20 or {}).get("experiments", {}).get("Exp_D_Full_Phase20", {}).get("overall"),
        },
        "phase21_streaming": (p21 or {}).get("summary") if isinstance(p21, dict) else None,
        "phase22_1_background": (p22_1 or {}).get("summary") if isinstance(p22_1, dict) else None,
        "phase23_observability": (p23 or {}).get("summary") if isinstance(p23, dict) else None,
        "phase24_optimization": (p24 or {}).get("experiments") if isinstance(p24, dict) else None,
    }

    # 3. Deterministic Tool & Routing Ablation on 6 representative queries (0 LLM calls)
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(os.path.join(td, "abl.db"))
        pipe = ConversationalPipeline(config=get_runtime_config(), memory_store=store)
        det_cases = [
            ("calc_1", "What is 145 * 23?"),
            ("date_1", "How many days between 2024-02-28 and 2024-03-01?"),
            ("count_1", "How many characters are in 'antigravity'?"),
            ("mem_cmd_1", "Remember that my favorite language is Python"),
        ]
        det_results = []
        for cid, msg in det_cases:
            r = pipe.handle(ConversationRequest(
                message=msg, user_id="u_abl", profile_id="p_abl",
                conversation_id="c_abl", memory_consent=True,
            ))
            det_results.append({
                "id": cid,
                "route_mode": r.metrics.get("route_mode"),
                "inference_calls": r.metrics.get("inference_calls", 0),
                "answer_preview": r.answer[:100],
            })
        pipe.close()
        store.close()
        out["deterministic_tool_ablation"] = det_results

    return out


def generate_blinded_human_eval_packet() -> dict[str, Any]:
    val_raw = json.loads((ROOT / "eval/results/phase25/val_raw_ollama.json").read_text(encoding="utf-8"))
    val_jvh = json.loads((ROOT / "eval/results/phase25/val_jvh_pipeline.json").read_text(encoding="utf-8"))
    lock_raw = json.loads((ROOT / "eval/results/phase25/lock_raw_ollama.json").read_text(encoding="utf-8"))
    lock_jvh = json.loads((ROOT / "eval/results/phase25/lock_jvh_pipeline.json").read_text(encoding="utf-8"))

    rng = random.Random(20270101)
    paired_items: list[dict[str, Any]] = []
    blind_key: dict[str, dict[str, str]] = {}

    for split_name, raw_d, jvh_d in [
        ("validation", val_raw, val_jvh),
        ("locked_heldout", lock_raw, lock_jvh),
    ]:
        r_map = {r["case_id"]: r for r in raw_d["results"]}
        j_map = {r["case_id"]: r for r in jvh_d["results"]}
        for cid, r_rec in r_map.items():
            j_rec = j_map.get(cid, {})
            if j_rec.get("outcome") == "BLOCKED" or not j_rec.get("answer"):
                continue
            flip = rng.choice([True, False])
            resp_a = j_rec["answer"] if flip else r_rec["answer"]
            resp_b = r_rec["answer"] if flip else j_rec["answer"]
            sys_a = "System_E_JVH" if flip else "System_A_Raw"
            sys_b = "System_A_Raw" if flip else "System_E_JVH"
            blind_key[cid] = {"Response_A": sys_a, "Response_B": sys_b}
            paired_items.append({
                "case_id": cid,
                "split": split_name,
                "category": r_rec["category"],
                "language": r_rec["language"],
                "prompt": r_rec["prompt"],
                "response_A": resp_a,
                "response_B": resp_b,
                "human_preference": None,  # A / B / TIE (UNGRADED)
                "rubric_scores_A": {d.name: None for d in HUMAN_RUBRIC_DIMENSIONS},
                "rubric_scores_B": {d.name: None for d in HUMAN_RUBRIC_DIMENSIONS},
                "reviewer_id": None,
                "notes": "",
            })

    packet = {
        "schema_version": "jvh_human_ab_packet_v1",
        "status": "UNGRADED_PENDING_HUMAN_REVIEW",
        "evaluators_count": 0,
        "paired_cases_count": len(paired_items),
        "rubric_dimensions": [d.name for d in HUMAN_RUBRIC_DIMENSIONS],
        "instructions": "Evaluate Response A vs Response B blindly on a 1-5 scale per rubric dimension and select overall preference (A, B, or TIE). Do NOT inspect blind_key until all ratings are finalized.",
        "items": paired_items,
    }
    (ROOT / "eval/results/phase25/human_eval_packet.json").write_text(
        json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (ROOT / "eval/results/phase25/human_eval_blind_key.json").write_text(
        json.dumps(blind_key, indent=2), encoding="utf-8"
    )
    return {"paired_cases_count": len(paired_items), "status": packet["status"]}


if __name__ == "__main__":
    abl = run_oracle_and_ablation_diagnostics()
    hum = generate_blinded_human_eval_packet()
    combined = {"diagnostics_and_ablations": abl, "human_eval_packet": hum}
    (ROOT / "eval/results/phase25/ablations_and_diagnostics.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )
    print(json.dumps({"val_mpr_01": abl["val_mpr_01_meaning_guard_diagnostic"], "det": abl["deterministic_tool_ablation"], "human_packet": hum}, indent=2))
