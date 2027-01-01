"""Phase 23 observability overhead & Phase 24 optimization baseline benchmark.

Uses deterministic fake-model ConversationalPipeline execution (no sleep() simulations)
and real SQLite / OS /proc/meminfo / resource.getrusage measurements.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jvh.config import ModelCapabilities, RuntimeConfig
from jvh.contracts import ConversationRequest
from jvh.memory import MemoryScope, MemoryStore
from jvh.observability import ObservabilityConfig, ObservabilityStore
from jvh.pipeline import ConversationalPipeline


class _DeterministicFakeClient:
    def chat(self, **kwargs: Any) -> Any:
        if not kwargs.get("stream"):
            return type(
                "FakeResp",
                (),
                {
                    "message": type("M", (), {"content": "I have noted that for you."})(),
                    "done_reason": "stop",
                    "prompt_eval_count": 48,
                    "eval_count": 10,
                    "eval_duration": 8_000_000,
                },
            )()
        return iter(
            [
                {"message": {"content": "I have "}, "done": False},
                {"message": {"content": "noted that for you."}, "done": True, "done_reason": "stop"},
            ]
        )


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _meminfo_mb() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            for key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                if line.startswith(f"{key}:"):
                    out[key] = round(int(line.split()[1]) / 1024.0, 2)
        if "SwapTotal" in out and "SwapFree" in out:
            out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    except Exception:
        pass
    return out


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return round(s[idx], 3)


def _run_pipeline_config(*, obs_enabled: bool, warmup: int = 3, measured: int = 20) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        ms = MemoryStore(db_path=os.path.join(tmp, "bench23.db"))
        sc = MemoryScope(user_id="u_b23", profile_id="p_b23", project_id="proj_b23", conversation_id="c_b23")
        ms.set_consent(sc, allow_facts=True, allow_checkpoints=True, allow_messages=True)
        obs = ObservabilityStore(
            ObservabilityConfig(enabled=obs_enabled, log_path=Path(tmp) / "telemetry.jsonl")
        )
        t_init0 = time.perf_counter()
        pipe = ConversationalPipeline(
            config=RuntimeConfig(model_name="qwen3:1.7b", num_ctx=4096, think_default=False),
            capabilities=ModelCapabilities(
                model_name="qwen3:1.7b",
                installed=True,
                digest="8f68893c685c",
                quantization="Q4_K_M",
                context_length=40960,
                supports_thinking=True,
                thinking_default=False,
            ),
            memory_store=ms,
            observability=obs,
        )
        pipe._client = _DeterministicFakeClient()
        init_ms = (time.perf_counter() - t_init0) * 1000.0

        latencies: list[float] = []
        ttft_validated: list[float] = []
        retrieval_lat: list[float] = []
        cold_turn_ms = 0.0

        cpu_start = time.process_time()
        wall_start = time.perf_counter()
        try:
            for i in range(warmup + measured):
                req = ConversationRequest(
                    message=f"Hello, my favorite city number {i} is Jaipur.",
                    user_id=sc.user_id,
                    profile_id=sc.profile_id,
                    project_id=sc.project_id,
                    conversation_id=sc.conversation_id,
                    memory_consent=True,
                )
                t0 = time.perf_counter()
                resp = pipe.handle(req)
                dt = (time.perf_counter() - t0) * 1000.0
                if i == 0:
                    cold_turn_ms = round(dt, 3)
                if i >= warmup:
                    latencies.append(dt)
                    retrieval_lat.append(float(resp.metrics.get("retrieval_ms") or 0.0))
                    if resp.metrics.get("ttft_validated_ms") is not None:
                        ttft_validated.append(float(resp.metrics["ttft_validated_ms"]))

            wall_elapsed = max(1e-6, time.perf_counter() - wall_start)
            cpu_elapsed = max(0.0, time.process_time() - cpu_start)
            agg_t0 = time.perf_counter()
            summary = pipe.observability_summary()
            agg_ms = (time.perf_counter() - agg_t0) * 1000.0
            rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
        finally:
            pipe.close()

        return {
            "obs_enabled": obs_enabled,
            "warmup_turns": warmup,
            "measured_turns": measured,
            "pipeline_init_ms": round(init_ms, 3),
            "cold_first_turn_ms": cold_turn_ms,
            "warm_median_ms": _percentile(latencies, 0.50),
            "warm_p95_ms": _percentile(latencies, 0.95),
            "warm_mean_ms": round(sum(latencies) / len(latencies), 3),
            "retrieval_median_ms": _percentile(retrieval_lat, 0.50),
            "ttft_validated_median_ms": _percentile(ttft_validated, 0.50) if ttft_validated else None,
            "cpu_utilization_pct": round(100.0 * cpu_elapsed / wall_elapsed, 2),
            "process_max_rss_mb": rss_mb,
            "aggregate_summary_ms": round(agg_ms, 3),
            "telemetry_events_recorded": summary.get("total_events", 0),
            "telemetry_dropped_events": summary.get("dropped_events", 0),
        }


def main() -> None:
    cfg_a = _run_pipeline_config(obs_enabled=False, warmup=3, measured=20)
    cfg_b = _run_pipeline_config(obs_enabled=True, warmup=3, measured=20)
    overhead_ms = round(cfg_b["warm_median_ms"] - cfg_a["warm_median_ms"], 3)

    report = {
        "phase": "23",
        "provenance": {
            "git_head": _git_head(),
            "python_version": platform.python_version(),
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "workload_type": "deterministic_fake_model_pipeline",
            "live_ollama_available": False,
            "reproduction_command": "python3 eval/results/phase23/run_phase23_baseline.py",
        },
        "host_memory_mb": _meminfo_mb(),
        "config_a_obs_disabled": cfg_a,
        "config_b_obs_enabled": cfg_b,
        "telemetry_median_overhead_ms": overhead_ms,
        "unavailable_live_model_metrics": {
            "model_loading_duration_ms": "UNAVAILABLE_NO_LIVE_OLLAMA",
            "prompt_eval_duration_ms": "UNAVAILABLE_NO_LIVE_OLLAMA",
            "generation_throughput_tok_s": "UNAVAILABLE_NO_LIVE_OLLAMA",
            "model_server_rss_mb": "UNAVAILABLE_NO_LIVE_OLLAMA",
        },
        "known_limitations": [
            "Ollama daemon is not running on localhost:11434 in this host environment.",
            "Foreground pipeline measurements use deterministic fake-model client (_DeterministicFakeClient).",
            "psutil is not installed; RSS is measured via resource.getrusage and system RAM/swap via /proc/meminfo.",
        ],
    }
    out_path = Path(__file__).resolve().parent / "phase23_baseline.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
