#!/usr/bin/env python3
"""Controlled dev-only hardware/parameter benchmark for qwen3:1.7b (NOT the locked 100 suite)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
import ollama

OUT = Path(__file__).resolve().parent / "model_benchmark.json"
MODEL = "qwen3:1.7b"
MODEL_DIGEST = "8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7"

PROMPTS = [
    ("short_greet", "Hi, how are you?"),
    ("explain_med", "Explain in 2 short paragraphs how HTTP caching works."),
    ("code_concise", "Write a short Python function to check if a word is a palindrome."),
]


def _mem_avail_mb() -> float | None:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / 1024.0, 1)
    return None


def _swap_used_mb() -> float | None:
    tot = free = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("SwapTotal:"):
            tot = int(line.split()[1]) / 1024.0
        elif line.startswith("SwapFree:"):
            free = int(line.split()[1]) / 1024.0
    return round(tot - free, 1) if (tot is not None and free is not None) else None


def run_one(client: ollama.Client, cfg_name: str, opts: dict, think: bool, prompt: str) -> dict:
    t0 = time.perf_counter()
    resp = client.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options=opts,
        think=think,
        keep_alive="5m",
    )
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    pt = resp.get("prompt_eval_count")
    gt = resp.get("eval_count")
    ped = resp.get("prompt_eval_duration")
    ed = resp.get("eval_duration")
    ld = resp.get("load_duration")
    ptps = round(pt / (ped / 1e9), 2) if (pt and ped) else None
    gtps = round(gt / (ed / 1e9), 2) if (gt and ed) else None
    return {
        "config": cfg_name,
        "think": think,
        "options": opts,
        "wall_ms": wall_ms,
        "load_ms": round(ld / 1e6, 1) if ld else None,
        "prompt_tokens": pt,
        "generated_tokens": gt,
        "prompt_tok_s": ptps,
        "gen_tok_s": gtps,
        "done_reason": resp.get("done_reason"),
        "mem_avail_mb": _mem_avail_mb(),
        "swap_used_mb": _swap_used_mb(),
    }


def main() -> None:
    client = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"), timeout=120.0)
    configs = [
        ("ctx2048_np128_rp1.15_thinkF", {"num_ctx": 2048, "num_predict": 128, "temperature": 0.2, "repeat_penalty": 1.15, "seed": 42}, False),
        ("ctx4096_np128_rp1.15_thinkF", {"num_ctx": 4096, "num_predict": 128, "temperature": 0.2, "repeat_penalty": 1.15, "seed": 42}, False),
        ("ctx4096_np256_rp1.05_thinkF", {"num_ctx": 4096, "num_predict": 256, "temperature": 0.2, "repeat_penalty": 1.05, "seed": 42}, False),
        ("ctx4096_np256_rp1.15_thinkF_tp0.9", {"num_ctx": 4096, "num_predict": 256, "temperature": 0.2, "top_p": 0.9, "top_k": 20, "repeat_penalty": 1.15, "seed": 42}, False),
        ("ctx4096_np256_rp1.15_thinkT", {"num_ctx": 4096, "num_predict": 256, "temperature": 0.2, "repeat_penalty": 1.15, "seed": 42}, True),
    ]
    rows = []
    # Cold/warm probe on short prompt
    cold = run_one(client, "warmup_probe", {"num_ctx": 4096, "num_predict": 32, "temperature": 0.0, "seed": 42}, False, "Hi.")
    for name, opts, think in configs:
        for pid, ptxt in PROMPTS:
            r = run_one(client, f"{name}|{pid}", opts, think, ptxt)
            rows.append(r)
            print(f"{name:34s} {pid:12s} wall={r['wall_ms']:7.1f}ms gen={r['gen_tok_s']} tok/s mem_avail={r['mem_avail_mb']}MB", flush=True)

    payload = {
        "model": MODEL,
        "model_digest": MODEL_DIGEST,
        "host_cpu": "Intel(R) Core(TM) Ultra 7 155H",
        "warmup": cold,
        "note": "Dev-only tuning probes (separate from locked 100-scenario suite). TTFT not directly exposed in non-streaming /api/chat.",
        "results": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {OUT} ({len(rows)} probes)")


if __name__ == "__main__":
    main()
