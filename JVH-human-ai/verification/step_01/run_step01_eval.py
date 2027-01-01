#!/usr/bin/env python3
"""Sequential Step 01 evaluation runner for qwen3:1.7b (Configs A, B, C).

Strictly uses isolated temp SQLite memory stores and local Ollama (zero mock answers,
zero real user DB modifications, zero hidden chain-of-thought stored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import ollama  # noqa: E402

MODEL = "qwen3:1.7b"
MODEL_DIGEST = "8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7"
SUITE_PATH = Path(__file__).resolve().parent / "test_suite_100.jsonl"


def _read_mem_available_mb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return None


def _read_rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return None


def _parse_rag_hits(rag_context: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    if not rag_context:
        return hits
    for i, line in enumerate(rag_context.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        m = re.match(r"\[Page\s+(\d+)\]\s*(.+)", line)
        page = int(m.group(1)) if m else i
        text = m.group(2) if m else line
        hits.append({"page": page, "text": text, "score": 0.90, "chunk_id": f"eval_c{i}", "doc_id": "eval_doc_v1"})
    return hits


def run_config_raw(scenarios: list[dict], out_path: Path, limit: int | None = None) -> None:
    """Configuration A: Direct Ollama qwen3:1.7b without JVH application logic."""
    client = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"), timeout=120.0)
    opts = {"temperature": 0.0, "seed": 42, "num_ctx": 4096, "num_predict": 256}
    selected = scenarios[:limit] if limit else scenarios
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for idx, s in enumerate(selected, 1):
            history: list[dict[str, str]] = []
            last_resp_text = ""
            prompt_toks = gen_toks = 0
            total_ms = 0.0
            gen_tps: float | None = None
            term_reason = "stop"
            err: str | None = None
            exec_status = "OK"

            for t_idx, user_msg in enumerate(s["input_messages"]):
                content = user_msg
                if s.get("rag_context") and t_idx == len(s["input_messages"]) - 1:
                    content = f"Reference excerpts:\n{s['rag_context']}\n\nQuestion: {user_msg}"
                msgs = list(history) + [{"role": "user", "content": content}]
                t0 = time.perf_counter()
                try:
                    resp = client.chat(model=MODEL, messages=msgs, options=opts, think=False, keep_alive="5m")
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    total_ms += dt_ms
                    msg = resp.get("message", {}) if isinstance(resp, dict) else getattr(resp, "message", {})
                    ans = (msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")) or ""
                    ans = ans.strip()
                    last_resp_text = ans
                    pt = resp.get("prompt_eval_count") if isinstance(resp, dict) else getattr(resp, "prompt_eval_count", None)
                    gt = resp.get("eval_count") if isinstance(resp, dict) else getattr(resp, "eval_count", None)
                    ed = resp.get("eval_duration") if isinstance(resp, dict) else getattr(resp, "eval_duration", None)
                    dr = resp.get("done_reason") if isinstance(resp, dict) else getattr(resp, "done_reason", "")
                    if pt:
                        prompt_toks += int(pt)
                    if gt:
                        gen_toks += int(gt)
                    if gt and ed and ed > 0:
                        gen_tps = round(float(gt) / (float(ed) / 1e9), 2)
                    if dr:
                        term_reason = str(dr)
                    history.append({"role": "user", "content": content})
                    history.append({"role": "assistant", "content": ans})
                except Exception as exc:
                    total_ms += (time.perf_counter() - t0) * 1000.0
                    err = f"{type(exc).__name__}: {exc}"
                    exec_status = "ERROR"
                    break

            rec = {
                "test_id": s["test_id"],
                "category": s["category"],
                "configuration": "A_raw_base_qwen17b",
                "model": MODEL,
                "model_digest": MODEL_DIGEST,
                "input_messages": s["input_messages"],
                "conversation_history": history[:-2] if len(history) >= 2 else [],
                "system_prompt": "",
                "effective_generation_parameters": {**opts, "think": False},
                "raw_answer": last_resp_text,
                "final_user_visible_answer": last_resp_text,
                "retrieved_evidence": _parse_rag_hits(s.get("rag_context", "")) if s.get("rag_context") else [],
                "routing_decision": "raw_direct",
                "validators_triggered": [],
                "retry_count": 0,
                "attempt_number": 1,
                "prompt_tokens": prompt_toks or None,
                "generated_tokens": gen_toks or None,
                "time_to_first_token_ms": None,
                "total_latency_ms": round(total_ms, 1),
                "tokens_per_second": gen_tps,
                "termination_reason": term_reason,
                "execution_status": exec_status,
                "error": err,
                "mem_available_mb": _read_mem_available_mb(),
                "rss_mb": _read_rss_mb(),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 10 == 0 or idx == len(selected):
                print(f"[A] {idx}/{len(selected)} {s['test_id']} {exec_status} {round(total_ms, 0)}ms {gen_tps} tok/s", flush=True)


def run_config_jvh(scenarios: list[dict], out_path: Path, config_label: str, limit: int | None = None) -> None:
    """Configurations B & C: Actual JVH ConversationalPipeline using qwen3:1.7b."""
    os.environ["JVH_MODEL"] = MODEL
    os.environ["JVH_NUM_CTX"] = "4096"
    os.environ["JVH_TIMEOUT_S"] = "120.0"

    from jvh.config import RuntimeConfig
    from jvh.contracts import ConversationRequest
    from jvh.memory import MemoryStore
    from jvh.pipeline import ConversationalPipeline
    import jvh.pipeline as pipe_mod

    # Force deterministic sampling for reproducible matched before/after comparison
    orig_build = pipe_mod.build_chat_options

    def _det_opts(*args: Any, **kw: Any) -> dict[str, Any]:
        o = orig_build(*args, **kw)
        o["temperature"] = 0.0
        o["seed"] = 42
        return o

    pipe_mod.build_chat_options = _det_opts
    selected = scenarios[:limit] if limit else scenarios
    out_path.parent.mkdir(parents=True, exist_ok=True)

    active_hits: dict[str, list[dict[str, Any]]] = {"hits": []}

    def _eval_retrieve(*args: Any, **kw: Any) -> list[dict[str, Any]]:
        top_k = int(kw.get("top_k", args[2] if len(args) >= 3 else 5))
        return list(active_hits["hits"][:top_k])

    with tempfile.TemporaryDirectory(prefix="jvh_step01_") as tmpdir:
        db_path = Path(tmpdir) / "eval_memory.db"
        mem_store = MemoryStore(str(db_path))
        cfg = RuntimeConfig(
            model_name=MODEL,
            num_ctx=4096,
            request_timeout_s=120.0,
            think_default=False,
        )
        pipe = ConversationalPipeline(
            config=cfg,
            memory_store=mem_store,
            retrieve_fn=_eval_retrieve,
        )
        try:
            with out_path.open("w", encoding="utf-8") as fout:
                for idx, s in enumerate(selected, 1):
                    uid = f"eval_{s['test_id']}"
                    sid = f"sess_{s['test_id']}"
                    history: list[dict[str, str]] = []
                    rag_hits = _parse_rag_hits(s.get("rag_context", ""))
                    has_book = bool(s.get("has_book"))
                    active_hits["hits"] = rag_hits

                    last_ans = ""
                    total_ms = 0.0
                    prompt_toks = gen_toks = 0
                    gen_tps: float | None = None
                    retries = 0
                    v_trig: list[str] = []
                    route_dec = ""
                    err: str | None = None
                    exec_status = "OK"
                    term_reason = "stop"

                    for t_idx, user_msg in enumerate(s["input_messages"]):
                        t0 = time.perf_counter()
                        try:
                            req = ConversationRequest(
                                message=user_msg,
                                history=list(history),
                                conversation_id=sid,
                                user_id=uid,
                                profile_id="eval_profile",
                                project_id="eval_project",
                                book_hash="eval_doc_v1" if has_book else None,
                                book_name="Eval Reference" if has_book else None,
                                authorized_doc_ids=("eval_doc_v1",) if has_book else (),
                                strict_book=bool(rag_hits),
                                memory_consent=True,
                                think=False,
                            )
                            resp = pipe.handle(req)
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            total_ms += dt_ms
                            last_ans = (getattr(resp, "answer", "") or "").strip()
                            metrics = getattr(resp, "metrics", {}) or {}
                            if isinstance(metrics, dict):
                                pt = metrics.get("prompt_tokens") or metrics.get("prompt_eval_count")
                                gt = metrics.get("generated_tokens") or metrics.get("completion_tokens") or metrics.get("eval_count")
                                if pt:
                                    prompt_toks += int(pt)
                                if gt:
                                    gen_toks += int(gt)
                                tps = metrics.get("tokens_per_second") or metrics.get("gen_tps")
                                if tps:
                                    gen_tps = round(float(tps), 2)
                                if metrics.get("done_reason"):
                                    term_reason = str(metrics["done_reason"])
                                elif getattr(resp, "truncated", False):
                                    term_reason = "length"
                                if metrics.get("llm_calls") and int(metrics["llm_calls"]) > 1:
                                    retries += int(metrics["llm_calls"]) - 1
                            rt = getattr(resp, "routing", None)
                            if rt is not None:
                                route_dec = f"{getattr(rt, 'primary_mode', '')}|ret={getattr(rt, 'should_retrieve', '')}|lang={getattr(rt, 'language', '')}"
                            warnings = list(getattr(resp, "warnings", []) or [])
                            if warnings:
                                v_trig.extend([str(w) for w in warnings])
                            history.append({"role": "user", "content": user_msg})
                            history.append({"role": "assistant", "content": last_ans})
                        except Exception as exc:
                            total_ms += (time.perf_counter() - t0) * 1000.0
                            err = f"{type(exc).__name__}: {exc}"
                            exec_status = "ERROR"
                            break

                    rec = {
                        "test_id": s["test_id"],
                        "category": s["category"],
                        "configuration": config_label,
                        "model": MODEL,
                        "model_digest": MODEL_DIGEST,
                        "input_messages": s["input_messages"],
                        "conversation_history": history[:-2] if len(history) >= 2 else [],
                        "system_prompt": "(jvh.behaviour_spec dynamic prompt)",
                        "effective_generation_parameters": {"temperature": 0.0, "seed": 42, "num_ctx": 4096, "think": False},
                        "raw_answer": last_ans,
                        "final_user_visible_answer": last_ans,
                        "retrieved_evidence": rag_hits if rag_hits else [],
                        "routing_decision": route_dec,
                        "validators_triggered": sorted(set(v_trig)),
                        "retry_count": retries,
                        "attempt_number": 1 + retries,
                        "prompt_tokens": prompt_toks or None,
                        "generated_tokens": gen_toks or None,
                        "time_to_first_token_ms": None,
                        "total_latency_ms": round(total_ms, 1),
                        "tokens_per_second": gen_tps,
                        "termination_reason": term_reason,
                        "execution_status": exec_status,
                        "error": err,
                        "mem_available_mb": _read_mem_available_mb(),
                        "rss_mb": _read_rss_mb(),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    if idx % 10 == 0 or idx == len(selected):
                        print(f"[{config_label[0]}] {idx}/{len(selected)} {s['test_id']} {exec_status} {round(total_ms, 0)}ms rt={route_dec}", flush=True)
        finally:
            pipe_mod.build_chat_options = orig_build
            if hasattr(pipe, "close"):
                pipe.close()
            if hasattr(mem_store, "close"):
                mem_store.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["A", "B", "C"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    sha = hashlib.sha256(SUITE_PATH.read_bytes()).hexdigest()
    print(f"SUITE_SHA256={sha}", flush=True)
    scenarios = [json.loads(l) for l in SUITE_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path = Path(args.out)

    if args.config == "A":
        run_config_raw(scenarios, out_path, args.limit)
    elif args.config == "B":
        run_config_jvh(scenarios, out_path, "B_jvh_before_qwen17b", args.limit)
    else:
        run_config_jvh(scenarios, out_path, "C_jvh_after_qwen17b", args.limit)


if __name__ == "__main__":
    main()
