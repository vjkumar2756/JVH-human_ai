"""Phase 20 Controlled Experiments (A / B / C / D) & Failure Attribution.

Compares:
- Exp A: Phase 19 single-stage retrieval baseline
- Exp B: Adaptive zero-LLM 2-hop RRF with top-1 anchor expansion
- Exp C: Bounded multi-anchor (top-N=2) 2-hop RRF
- Exp D: Full Phase 20 (Evidence-slot + multi-chapter + cross-doc + cross-memory + EvidenceChain validation)

Measures dev and independent eval splits separately, plus latency, peak Python
traced RAM, additional LLM calls, and Task 31 root-cause failure classification.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.results.phase20.phase20_scenarios import (
    DOC_ALPHA_ID,
    DOC_ALPHA_PAGES,
    DOC_BETA_ID,
    DOC_BETA_PAGES,
    DOC_GAMMA_ID,
    DOC_GAMMA_PAGES,
    PHASE20_SCENARIOS,
    SYNTHETIC_EPISODES,
    SYNTHETIC_MEMORIES,
)
from jvh.config import RuntimeConfig
from jvh.doc_rag import (
    ChunkStrategy,
    HybridDocumentIndex,
    RetrievalPlan,
    build_retrieval_plan,
    chunk_document_pages,
)
from jvh.memory import MemoryScope, MemoryStore
from jvh.memory_retrieval import (
    DerivedMemoryIndex,
    RetrievalBudget,
    SemanticMemoryQuery,
    retrieve_memories,
)
from jvh.reasoning import (
    EvidenceCompleteness,
    EvidenceNode,
    ReasoningTaskCategory,
    build_evidence_chain,
    build_reasoning_plan,
    run_multihop_document_retrieval,
    run_multihop_memory_retrieval,
)


def _source_fingerprint() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "jvh").glob("*.py")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _run_experiment(
    exp_name: str,
    doc_indexes: dict[str, HybridDocumentIndex],
    store: MemoryStore,
    mem_idx: DerivedMemoryIndex,
    scope: MemoryScope,
) -> dict[str, Any]:
    tracemalloc.start()
    t_suite0 = time.perf_counter()

    def _doc_ret_fn(doc_id: str, q: str, k: int, plan: RetrievalPlan | None = None) -> list[dict[str, Any]]:
        idx = doc_indexes.get(doc_id)
        if idx is None:
            return []
        eff_plan = plan or build_retrieval_plan(q, should_retrieve="book_explicit", primary_mode="book_qa", doc_scope=doc_id, top_k=k)
        hits, _ = idx.retrieve(eff_plan)
        return hits[:k]

    cases: list[dict[str, Any]] = []
    unnecessary_activations = 0
    no_reasoning_total = 0

    for sc in PHASE20_SCENARIOS:
        t0 = time.perf_counter()
        r_plan = build_reasoning_plan(
            sc.query,
            primary_mode="book_qa" if (sc.active_doc_id or sc.authorized_doc_ids) else "general_knowledge",
            should_retrieve="book_explicit" if (sc.active_doc_id or sc.authorized_doc_ids) else "none",
            authorized_doc_ids=sc.authorized_doc_ids or ((sc.active_doc_id,) if sc.active_doc_id else ()),
            history=list(sc.history),
        )
        if sc.category == "NO_REASONING_REQUIRED":
            no_reasoning_total += 1
            if r_plan.requires_multihop:
                unnecessary_activations += 1

        retrieved_ids: list[str] = []
        nodes: list[EvidenceNode] = []
        anchors_count = 0

        if exp_name == "Exp_A_Phase19_Baseline":
            if sc.active_doc_id:
                p = build_retrieval_plan(sc.query, should_retrieve="book_explicit", primary_mode="book_qa", doc_scope=sc.active_doc_id, history=list(sc.history), top_k=5)
                hits, _ = doc_indexes[sc.active_doc_id].retrieve(p)
                for h in hits:
                    retrieved_ids.append(f"{sc.active_doc_id}:p{h.get('page')}")
            elif sc.authorized_doc_ids:
                d0 = sc.authorized_doc_ids[0]
                p = build_retrieval_plan(sc.query, should_retrieve="book_explicit", primary_mode="book_qa", doc_scope=d0, top_k=5)
                hits, _ = doc_indexes[d0].retrieve(p)
                for h in hits:
                    retrieved_ids.append(f"{d0}:p{h.get('page')}")
            elif sc.required_evidence_ids:
                mres = retrieve_memories(
                    SemanticMemoryQuery(scope=scope, query_text=sc.query, budget=RetrievalBudget(max_selected=5, max_tokens=240)),
                    memory_store=store,
                    derived_index=mem_idx,
                )
                for c in mres.selected:
                    retrieved_ids.append(f"mem:{c.fact_id}")

        elif exp_name in ("Exp_B_Top1_2Hop_RRF", "Exp_C_TopN_2Hop_RRF"):
            anc_mode = "top1" if exp_name == "Exp_B_Top1_2Hop_RRF" else "top_n"
            if sc.active_doc_id or sc.authorized_doc_ids:
                d0 = sc.active_doc_id or sc.authorized_doc_ids[0]
                # Force single-doc 2-hop only (no multi-chapter/cross-doc slot splitting yet)
                b_plan = build_reasoning_plan(
                    sc.query,
                    primary_mode="book_qa",
                    should_retrieve="book_explicit",
                    authorized_doc_ids=(d0,),
                    history=list(sc.history),
                )
                if b_plan.task_category in (ReasoningTaskCategory.CROSS_CHAPTER, ReasoningTaskCategory.CROSS_DOCUMENT):
                    b_plan.task_category = ReasoningTaskCategory.BRIDGE_ENTITY
                    b_plan.requires_multihop = True
                    b_plan.max_hops = 2
                hits, ancs, _ = run_multihop_document_retrieval(
                    b_plan,
                    _doc_ret_fn,
                    doc_indexes=doc_indexes,
                    anchor_mode=anc_mode,
                    top_k=5,
                )
                anchors_count = len(ancs)
                for h in hits:
                    retrieved_ids.append(f"{h.get('doc_id', d0)}:p{h.get('page')}")
            elif sc.required_evidence_ids:
                mres = retrieve_memories(
                    SemanticMemoryQuery(scope=scope, query_text=sc.query, budget=RetrievalBudget(max_selected=5, max_tokens=240)),
                    memory_store=store,
                    derived_index=mem_idx,
                )
                for c in mres.selected:
                    retrieved_ids.append(f"mem:{c.fact_id}")

        else:  # Exp_D_Full_Phase20
            if sc.active_doc_id or sc.authorized_doc_ids:
                hits, ancs, _ = run_multihop_document_retrieval(
                    r_plan,
                    _doc_ret_fn,
                    doc_indexes=doc_indexes,
                    anchor_mode="top_n",
                    top_k=5,
                )
                anchors_count = len(ancs)
                for h in hits:
                    did = h.get("doc_id") or sc.active_doc_id or sc.authorized_doc_ids[0]
                    retrieved_ids.append(f"{did}:p{h.get('page')}")
                    nodes.append(
                        EvidenceNode(
                            node_id=f"{did}:p{h.get('page')}",
                            source_type="document",
                            text=str(h.get("primary_text") or h.get("text") or ""),
                            doc_id=did,
                            page=h.get("page"),
                            chapter=str(h.get("chapter") or ""),
                            hop=int(h.get("hop", 1)),
                        )
                    )
            elif sc.required_evidence_ids or sc.expected_completeness != "COMPLETE":
                m_nodes, ancs = run_multihop_memory_retrieval(
                    r_plan,
                    SYNTHETIC_MEMORIES,
                    SYNTHETIC_EPISODES,
                    top_k=5,
                )
                anchors_count = len(ancs)
                nodes.extend(m_nodes)
                for n in m_nodes:
                    retrieved_ids.append(n.node_id)

        chain = build_evidence_chain(r_plan, nodes) if nodes else None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        req = set(sc.required_evidence_ids)
        ret = set(retrieved_ids)
        bridge_req = set(sc.bridge_evidence_ids)

        full_rec = 1.0 if (not req or req.issubset(ret)) else 0.0
        part_rec = (len(req & ret) / len(req)) if req else 1.0
        bridge_rec = (len(bridge_req & ret) / len(bridge_req)) if bridge_req else None

        # Root-cause attribution for misses (Task 31)
        failure_cause = None
        if full_rec < 1.0:
            if not ret:
                failure_cause = "FIRST_HOP_FAILURE"
            elif bridge_req and not bridge_req.issubset(ret):
                failure_cause = "ANCHOR_FAILURE"
            else:
                failure_cause = "SECOND_HOP_FAILURE"

        cases.append({
            "id": sc.scenario_id,
            "split": sc.split,
            "category": sc.category,
            "expected_multihop": sc.expected_multihop,
            "triggered_multihop": r_plan.requires_multihop,
            "full_recall": full_rec,
            "partial_recall": round(part_rec, 4),
            "bridge_recall": bridge_rec,
            "anchors_count": anchors_count,
            "completeness": chain.completeness.value if chain else "N/A",
            "computations": [c.summary for c in chain.computations] if chain else [],
            "failure_cause": failure_cause,
            "latency_ms": round(dt_ms, 3),
        })

    total_ms = (time.perf_counter() - t_suite0) * 1000.0
    _curr, peak_ram = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        mh = [r for r in sub if r["expected_multihop"] and any(s.scenario_id == r["id"] and s.required_evidence_ids for s in PHASE20_SCENARIOS)]
        sh = [r for r in sub if not r["expected_multihop"] and any(s.scenario_id == r["id"] and s.required_evidence_ids for s in PHASE20_SCENARIOS)]
        br = [r["bridge_recall"] for r in sub if r["bridge_recall"] is not None]
        return {
            "n_multihop": len(mh),
            "multihop_full_recall_at_5": round(sum(r["full_recall"] for r in mh) / max(1, len(mh)), 4),
            "multihop_partial_recall_at_5": round(sum(r["partial_recall"] for r in mh) / max(1, len(mh)), 4),
            "n_singlehop": len(sh),
            "singlehop_full_recall_at_5": round(sum(r["full_recall"] for r in sh) / max(1, len(sh)), 4),
            "bridge_recall": round(sum(br) / max(1, len(br)), 4),
        }

    return {
        "experiment": exp_name,
        "overall": _agg(cases),
        "dev_split": _agg([c for c in cases if c["split"] == "dev"]),
        "eval_split": _agg([c for c in cases if c["split"] == "eval"]),
        "unnecessary_multihop_activation": f"{unnecessary_activations}/{no_reasoning_total}",
        "mean_latency_ms": round(sum(c["latency_ms"] for c in cases) / max(1, len(cases)), 3),
        "total_suite_ms": round(total_ms, 2),
        "peak_traced_ram_kb": round(peak_ram / 1024.0, 2),
        "extra_inference_calls": 0,
        "cases": cases,
    }


def main() -> None:
    alpha_c, alpha_pm = chunk_document_pages(DOC_ALPHA_PAGES, doc_id=DOC_ALPHA_ID, strategy=ChunkStrategy.PARENT_CHILD)
    beta_c, beta_pm = chunk_document_pages(DOC_BETA_PAGES, doc_id=DOC_BETA_ID, strategy=ChunkStrategy.PARENT_CHILD)
    gamma_c, gamma_pm = chunk_document_pages(DOC_GAMMA_PAGES, doc_id=DOC_GAMMA_ID, strategy=ChunkStrategy.PARENT_CHILD)
    doc_indexes = {
        DOC_ALPHA_ID: HybridDocumentIndex(DOC_ALPHA_ID, alpha_c, parent_map=alpha_pm),
        DOC_BETA_ID: HybridDocumentIndex(DOC_BETA_ID, beta_c, parent_map=beta_pm),
        DOC_GAMMA_ID: HybridDocumentIndex(DOC_GAMMA_ID, gamma_c, parent_map=gamma_pm),
    }

    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(db_path=Path(td) / "mem.db")
        scope = MemoryScope(user_id="u_p20", profile_id="p_p20", conversation_id="c_p20")
        store.set_consent(scope, allow_facts=True)
        with store._connect() as conn:
            for m in SYNTHETIC_MEMORIES:
                st = "superseded" if m["status"] == "SUPERSEDED" else "approved"
                conn.execute(
                    """INSERT INTO memory_facts (fact_id, user_id, profile_id, project_id, doc_id, key, value, status, subject, valid_at, invalid_at, confidence, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (m["fact_id"], "u_p20", "p_p20", "", "", m["key"], m["value"], st, m["subject"], m["valid_at"], m["invalid_at"], m["confidence"], "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
                )
        mem_idx = DerivedMemoryIndex(store, register_deletion_handler=True)

        exps = {}
        for name in (
            "Exp_A_Phase19_Baseline",
            "Exp_B_Top1_2Hop_RRF",
            "Exp_C_TopN_2Hop_RRF",
            "Exp_D_Full_Phase20",
        ):
            exps[name] = _run_experiment(name, doc_indexes, store, mem_idx, scope)

    summary = {
        "source_fingerprint": _source_fingerprint(),
        "model": getattr(RuntimeConfig(), "ollama_model", "qwen3:1.7b"),
        "n_scenarios": len(PHASE20_SCENARIOS),
        "experiments": exps,
    }
    out_path = Path(__file__).resolve().parent / "phase20_experiments.json"
    out_path.write_text(json.dumps(summary, indent=2))

    for name, res in exps.items():
        print(f"=== {name} ===")
        print("  overall:", res["overall"])
        print("  dev:    ", res["dev_split"])
        print("  eval:   ", res["eval_split"])
        print("  lat_ms:", res["mean_latency_ms"], "ram_kb:", res["peak_traced_ram_kb"], "unnecessary:", res["unnecessary_multihop_activation"])


if __name__ == "__main__":
    main()

