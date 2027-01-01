"""Centralized configuration and generation budgets for JVH Human AI."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BOOKS_DIR = DATA_DIR / "books"
MEMORY_DB_PATH = DATA_DIR / "memory.db"
CONVERSATIONS_DIR = PROJECT_ROOT / "conversations"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.environ.get("JVH_MODEL", "qwen3:1.7b")
CRITIC_MODE = os.environ.get("JVH_CRITIC_MODE", "off").strip().lower()
if CRITIC_MODE not in ("off", "shadow", "manual"):
    CRITIC_MODE = "off"
CRITIC_DEBUG = os.environ.get("JVH_CRITIC_DEBUG", "0").strip() == "1"
REQUEST_TIMEOUT_S = float(os.environ.get("JVH_TIMEOUT_S", "180.0"))
KEEP_ALIVE = os.environ.get("JVH_KEEP_ALIVE", "5m")

NUM_CTX = int(os.environ.get("JVH_NUM_CTX", "4096"))
MAX_SAFE_NUM_CTX = 16384
CONTEXT_TOKEN_BUDGET = 2800  # Leave headroom for system prompt, retrieved chunks & response

# Retrieval thresholds calibrated separately by channel (NEVER compare RRF scores to these!)
RAG_TOP_K = 5
RAG_MIN_SCORE = 0.28       # Dense cosine similarity floor for paraphrase-multilingual-MiniLM-L12-v2
RAG_STRONG_SCORE = 0.42    # Dense cosine similarity strong match for implicit/follow-up queries
RAG_BM25_MIN_SCORE = 3.0   # Okapi BM25 floor for sparse-only exact/lexical candidate eligibility
RAG_BM25_STRONG_SCORE = 5.0  # Okapi BM25 strong exact-entity/lexical signal when dense is weak/absent
RAG_MAX_CONTEXT_TOKENS = 900
MAX_GROUNDING_RETRIES = 1  # Bounded corrective generation limit for factual/citation failures

# Dynamic generation budgets (mode -> (num_predict, temperature))
MODE_BUDGETS: dict[str, tuple[int, float]] = {
    "greeting": (32, 0.5),
    "farewell": (32, 0.45),
    "acknowledgment": (32, 0.4),
    "emotional_grief": (160, 0.3),
    "emotional_listen": (140, 0.35),
    "emotional_safety": (180, 0.2),
    "ambiguous": (100, 0.3),
    "casual": (110, 0.45),
    "advice": (384, 0.35),
    "general_knowledge": (384, 0.25),
    "technical": (512, 0.2),
    "book_question": (448, 0.2),
    "book_discuss": (448, 0.35),
    "book_followup": (448, 0.3),
    "grammar_edit": (320, 0.1),
    "translation": (320, 0.15),
    "summarization": (448, 0.2),
    "creative_writing": (448, 0.65),
    "memory_command": (96, 0.1),
    "deterministic_tool": (64, 0.0),
}

REPEAT_PENALTY = 1.15
REPEAT_LAST_N = 64
TOP_P: float | None = None
TOP_K: int | None = None
THINK_DEFAULT = False
MAX_VALIDATOR_RETRIES = 1
MIN_FREE_RAM_MB = 1536.0


class RuntimeConfigError(ValueError):
    """Raised when runtime model configuration is invalid or incompatible."""


@dataclass(frozen=True)
class ModelCapabilities:
    """Verified runtime metadata & capabilities returned by Ollama."""

    model_name: str
    installed: bool = False
    digest: str = ""
    size_bytes: int = 0
    architecture: str = ""
    parameter_size: str = ""
    quantization: str = ""
    context_length: int = 0
    supports_thinking: bool = False
    thinking_default: bool = False
    stop_tokens: tuple[str, ...] = ()
    license: str = ""
    raw_capabilities: tuple[str, ...] = ()
    error: str = ""


@dataclass(frozen=True)
class RuntimeConfig:
    """Single authoritative model & inference runtime configuration."""

    ollama_host: str = OLLAMA_HOST
    model_name: str = MODEL_NAME
    request_timeout_s: float = REQUEST_TIMEOUT_S
    keep_alive: str = KEEP_ALIVE
    num_ctx: int = NUM_CTX
    max_safe_num_ctx: int = MAX_SAFE_NUM_CTX
    repeat_penalty: float = REPEAT_PENALTY
    repeat_last_n: int = REPEAT_LAST_N
    top_p: float | None = TOP_P
    top_k: int | None = TOP_K
    think_default: bool = THINK_DEFAULT
    enable_selective_thinking: bool = False
    num_thread: int | None = None
    num_batch: int | None = None
    profile_name: str = "BALANCED"
    deterministic_social_fast_path: bool = False
    resource_adaptation_enabled: bool = True
    cache_max_entries: int = 256
    min_free_ram_mb: float = MIN_FREE_RAM_MB
    critic_mode: str = CRITIC_MODE
    critic_debug: bool = CRITIC_DEBUG
    mode_budgets: dict[str, tuple[int, float]] = field(default_factory=lambda: dict(MODE_BUDGETS))

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "ollama_host": self.ollama_host,
            "model": self.model_name,
            "profile_name": self.profile_name,
            "num_ctx": self.num_ctx,
            "num_thread": self.num_thread,
            "num_batch": self.num_batch,
            "think_default": self.think_default,
            "enable_selective_thinking": self.enable_selective_thinking,
            "deterministic_social_fast_path": self.deterministic_social_fast_path,
            "resource_adaptation_enabled": self.resource_adaptation_enabled,
            "cache_max_entries": self.cache_max_entries,
            "repeat_penalty": self.repeat_penalty,
            "repeat_last_n": self.repeat_last_n,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "keep_alive": self.keep_alive,
            "request_timeout_s": self.request_timeout_s,
        }


# Documented Ollama option support status verified against Ollama 0.40.26
SUPPORTED_OLLAMA_OPTIONS: dict[str, str] = {
    "num_thread": "SUPPORTED",
    "num_ctx": "SUPPORTED",
    "num_batch": "SUPPORTED",
    "num_predict": "SUPPORTED",
    "keep_alive": "SUPPORTED",
    "repeat_penalty": "SUPPORTED",
    "repeat_last_n": "SUPPORTED",
    "think": "SUPPORTED",
    "kv_cache_type": "UNVERIFIED_SERVER_ENV_ONLY",
    "flash_attention": "UNVERIFIED_SERVER_ENV_ONLY",
}

_LOW_LATENCY_BUDGETS: dict[str, tuple[int, float]] = {
    **MODE_BUDGETS,
    "casual": (160, 0.45),
    "general_knowledge": (280, 0.25),
    "advice": (280, 0.35),
    "technical": (384, 0.2),
}

RUNTIME_PROFILES: dict[str, dict[str, Any]] = {
    "BALANCED": {
        "num_ctx": 4096,
        "num_thread": None,
        "keep_alive": "5m",
        "deterministic_social_fast_path": False,
        "resource_adaptation_enabled": True,
        "cache_max_entries": 256,
        "mode_budgets": dict(MODE_BUDGETS),
        "description": "Default balanced profile: 4096 ctx, Ollama auto P-core threads, 5m residency, safe deterministic social fast-path.",
    },
    "LOW_MEMORY": {
        "num_ctx": 2048,
        "num_thread": 8,
        "keep_alive": "2m",
        "deterministic_social_fast_path": True,
        "resource_adaptation_enabled": True,
        "cache_max_entries": 128,
        "mode_budgets": dict(_LOW_LATENCY_BUDGETS),
        "description": "Low-RAM profile: 2048 ctx (saves ~344 MiB KV/model overhead vs 4096), 8 P-core threads, 2m residency, bounded cache.",
    },
    "LOW_LATENCY": {
        "num_ctx": 3072,
        "num_thread": 8,
        "keep_alive": "10m",
        "deterministic_social_fast_path": True,
        "resource_adaptation_enabled": True,
        "cache_max_entries": 512,
        "mode_budgets": dict(_LOW_LATENCY_BUDGETS),
        "description": "Low-latency profile: 3072 ctx, 8 P-core threads, 10m residency, tighter output budgets to curb 3.5 tok/s decode tail.",
    },
    "QUALITY_PRIORITY": {
        "num_ctx": 4096,
        "num_thread": 8,
        "keep_alive": "5m",
        "deterministic_social_fast_path": False,
        "resource_adaptation_enabled": True,
        "cache_max_entries": 256,
        "mode_budgets": dict(MODE_BUDGETS),
        "description": "Quality-priority profile: 4096 ctx, full output budgets, model-backed social replies.",
    },
}


def get_runtime_profile(profile_name: str | None = None) -> RuntimeConfig:
    """Return an authoritative RuntimeConfig for a named Phase 24 profile."""
    key = (profile_name or os.environ.get("JVH_PROFILE") or "BALANCED").strip().upper()
    if key not in RUNTIME_PROFILES:
        raise RuntimeConfigError(
            f"Unknown runtime profile '{key}'. Expected one of: {sorted(RUNTIME_PROFILES)}."
        )
    spec = RUNTIME_PROFILES[key]
    top_p_env = os.environ.get("JVH_TOP_P")
    top_k_env = os.environ.get("JVH_TOP_K")
    nt_env = os.environ.get("JVH_NUM_THREAD")
    nb_env = os.environ.get("JVH_NUM_BATCH")
    return RuntimeConfig(
        ollama_host=os.environ.get("OLLAMA_HOST", OLLAMA_HOST),
        model_name=os.environ.get("JVH_MODEL", MODEL_NAME),
        request_timeout_s=float(os.environ.get("JVH_TIMEOUT_S", str(REQUEST_TIMEOUT_S))),
        keep_alive=os.environ.get("JVH_KEEP_ALIVE", str(spec["keep_alive"])),
        num_ctx=int(os.environ.get("JVH_NUM_CTX", str(spec["num_ctx"]))),
        num_thread=int(nt_env) if nt_env else spec["num_thread"],
        num_batch=int(nb_env) if nb_env else None,
        profile_name=key,
        deterministic_social_fast_path=_parse_bool_env(
            "JVH_FAST_SOCIAL", bool(spec["deterministic_social_fast_path"])
        ),
        resource_adaptation_enabled=_parse_bool_env(
            "JVH_RESOURCE_ADAPT", bool(spec["resource_adaptation_enabled"])
        ),
        cache_max_entries=int(spec["cache_max_entries"]),
        repeat_penalty=float(os.environ.get("JVH_REPEAT_PENALTY", str(REPEAT_PENALTY))),
        repeat_last_n=int(os.environ.get("JVH_REPEAT_LAST_N", str(REPEAT_LAST_N))),
        top_p=float(top_p_env) if top_p_env else TOP_P,
        top_k=int(top_k_env) if top_k_env else TOP_K,
        think_default=_parse_bool_env("JVH_THINK", THINK_DEFAULT),
        enable_selective_thinking=_parse_bool_env("JVH_SELECTIVE_THINK", False),
        mode_budgets=dict(spec["mode_budgets"]),
    )


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise RuntimeConfigError(
        f"Invalid boolean value '{raw}' for {name}. Expected one of: true/false/1/0/yes/no/on/off."
    )


def get_runtime_config() -> RuntimeConfig:
    """Load the authoritative RuntimeConfig from environment variables with safe defaults."""
    return get_runtime_profile(os.environ.get("JVH_PROFILE", "BALANCED"))


_MEMINFO_CACHE: tuple[float, dict[str, float]] = (0.0, {})


def read_host_memory_mb(*, max_age_s: float = 1.0) -> dict[str, float]:
    """Read MemTotal/MemAvailable/SwapTotal/SwapUsed in MiB with 1s bounded caching."""
    global _MEMINFO_CACHE
    now = time.monotonic()
    ts, cached = _MEMINFO_CACHE
    if cached and (now - ts) < max_age_s:
        return dict(cached)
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
    if out:
        _MEMINFO_CACHE = (now, out)
    return dict(out)


def assess_resource_pressure(config: RuntimeConfig | None = None) -> dict[str, Any]:
    """Classify current host RAM/swap pressure into NORMAL, ELEVATED, or CRITICAL."""
    cfg = config or get_runtime_config()
    mem = read_host_memory_mb()
    avail = mem.get("MemAvailable")
    swap_used = mem.get("SwapUsed", 0.0)
    if avail is None:
        return {"level": "UNKNOWN", "mem_available_mb": None, "swap_used_mb": None, "defer_background": False, "evict_caches": False}
    if avail < max(768.0, cfg.min_free_ram_mb * 0.5) or swap_used > 1536.0:
        level = "CRITICAL"
    elif avail < cfg.min_free_ram_mb or swap_used > 768.0:
        level = "ELEVATED"
    else:
        level = "NORMAL"
    return {
        "level": level,
        "mem_available_mb": avail,
        "swap_used_mb": swap_used,
        "defer_background": bool(cfg.resource_adaptation_enabled and level in ("ELEVATED", "CRITICAL")),
        "evict_caches": bool(cfg.resource_adaptation_enabled and level == "CRITICAL"),
    }


def validate_ollama_host(host: str) -> str | None:
    """Return error message if host URL is invalid, else None."""
    s = (host or "").strip()
    if not s:
        return "OLLAMA_HOST is empty."
    parsed = urlparse(s)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return f"Invalid OLLAMA_HOST URL '{s}'. Expected http(s)://host[:port]."
    return None


def validate_runtime_config(
    config: RuntimeConfig,
    caps: ModelCapabilities | None = None,
    *,
    requested_think: bool | None = None,
    available_ram_mb: float | None = None,
) -> tuple[bool, list[str], list[str]]:
    """Validate runtime config against safe limits and model capabilities.

    Returns `(is_valid, errors, warnings)`.
    """
    errors: list[str] = []
    warnings: list[str] = []

    host_err = validate_ollama_host(config.ollama_host)
    if host_err:
        errors.append(host_err)

    if not (config.model_name or "").strip():
        errors.append("MODEL_NAME (JVH_MODEL) is empty.")

    if config.num_ctx < 256:
        errors.append(f"num_ctx={config.num_ctx} is too small (minimum 256).")
    elif config.num_ctx > config.max_safe_num_ctx:
        errors.append(
            f"num_ctx={config.num_ctx} exceeds safe host limit {config.max_safe_num_ctx}."
        )

    if config.request_timeout_s <= 0:
        errors.append(f"request_timeout_s={config.request_timeout_s} must be > 0.")

    if config.repeat_penalty <= 0:
        errors.append(f"repeat_penalty={config.repeat_penalty} must be > 0.")

    if config.repeat_last_n < 0:
        errors.append(f"repeat_last_n={config.repeat_last_n} must be >= 0.")

    if config.top_p is not None and not (0.0 < config.top_p <= 1.0):
        errors.append(f"top_p={config.top_p} must be in (0, 1].")

    if config.top_k is not None and config.top_k < 1:
        errors.append(f"top_k={config.top_k} must be >= 1.")

    if config.num_thread is not None and config.num_thread < 1:
        errors.append(f"num_thread={config.num_thread} must be >= 1.")

    if config.num_batch is not None and config.num_batch < 1:
        errors.append(f"num_batch={config.num_batch} must be >= 1.")

    if caps is not None:
        if not caps.installed:
            errors.append(
                f"Model '{config.model_name}' is not installed on {config.ollama_host}."
                + (f" ({caps.error})" if caps.error else "")
            )
        else:
            if caps.context_length > 0 and config.num_ctx > caps.context_length:
                errors.append(
                    f"num_ctx={config.num_ctx} exceeds model context_length={caps.context_length}."
                )
            effective_think = config.think_default if requested_think is None else requested_think
            if effective_think and not caps.supports_thinking:
                errors.append(
                    f"Conflicting config: think=True requested, but model '{config.model_name}' "
                    "does not advertise 'thinking' capability."
                )
            if config.enable_selective_thinking and not caps.supports_thinking:
                warnings.append(
                    f"Selective thinking disabled: model '{config.model_name}' does not support 'thinking'."
                )
            if (
                available_ram_mb is not None
                and caps.size_bytes > 0
                and (available_ram_mb - (caps.size_bytes / (1024 * 1024))) < config.min_free_ram_mb
            ):
                warnings.append(
                    f"Tight RAM headroom: model '{config.model_name}' is "
                    f"{caps.size_bytes / (1024**3):.1f} GiB with {available_ram_mb / 1024:.1f} GiB available."
                )

    return (len(errors) == 0), errors, warnings


def build_chat_options(
    mode: str,
    config: RuntimeConfig,
    *,
    num_predict_override: int | None = None,
    temperature_override: float | None = None,
) -> dict[str, Any]:
    """Build consistent Ollama generation options from the authoritative RuntimeConfig."""
    default_predict, default_temp = config.mode_budgets.get(mode, (384, 0.3))
    opts: dict[str, Any] = {
        "num_ctx": config.num_ctx,
        "num_predict": num_predict_override if num_predict_override is not None else default_predict,
        "temperature": temperature_override if temperature_override is not None else default_temp,
        "repeat_penalty": config.repeat_penalty,
        "repeat_last_n": config.repeat_last_n,
    }
    if config.top_p is not None:
        opts["top_p"] = config.top_p
    if config.top_k is not None:
        opts["top_k"] = config.top_k
    if config.num_thread is not None:
        opts["num_thread"] = config.num_thread
    if config.num_batch is not None:
        opts["num_batch"] = config.num_batch
    return opts


def probe_ollama_runtime(client: Any, model_name: str) -> ModelCapabilities:
    """Query Ollama `list()` and `show(model_name)` to inspect actual installed capabilities."""
    digest = ""
    size_bytes = 0
    installed = False
    try:
        listed = client.list()
        models = getattr(listed, "models", None) or (listed.get("models", []) if isinstance(listed, dict) else [])
        target_norm = model_name if ":" in model_name else f"{model_name}:latest"
        for m in models:
            name = getattr(m, "model", None) or (m.get("model") or m.get("name", "") if isinstance(m, dict) else "")
            if name in (model_name, target_norm):
                installed = True
                digest = str(getattr(m, "digest", None) or (m.get("digest", "") if isinstance(m, dict) else ""))[:12]
                size_bytes = int(getattr(m, "size", 0) or (m.get("size", 0) if isinstance(m, dict) else 0))
                break
    except Exception as exc:
        return ModelCapabilities(model_name=model_name, installed=False, error=f"Cannot reach Ollama: {exc}")

    if not installed:
        return ModelCapabilities(
            model_name=model_name,
            installed=False,
            error=f"Tag '{model_name}' not found in `ollama list`.",
        )

    try:
        info = client.show(model_name)
    except Exception as exc:
        return ModelCapabilities(
            model_name=model_name,
            installed=False,
            digest=digest,
            size_bytes=size_bytes,
            error=f"ollama show failed: {exc}",
        )

    details = getattr(info, "details", None) or (info.get("details", {}) if isinstance(info, dict) else {})
    model_info = getattr(info, "modelinfo", None) or (info.get("model_info", {}) if isinstance(info, dict) else {})
    raw_caps = tuple(
        str(c) for c in (getattr(info, "capabilities", None) or (info.get("capabilities", []) if isinstance(info, dict) else ()))
    )
    arch = str(
        getattr(details, "family", None)
        or (details.get("family", "") if isinstance(details, dict) else "")
    )
    param_size = str(
        getattr(details, "parameter_size", None)
        or (details.get("parameter_size", "") if isinstance(details, dict) else "")
    )
    quant = str(
        getattr(details, "quantization_level", None)
        or (details.get("quantization_level", "") if isinstance(details, dict) else "")
    )

    ctx_len = 0
    if isinstance(model_info, dict):
        for k, v in model_info.items():
            if k.endswith(".context_length"):
                try:
                    ctx_len = int(v)
                    break
                except (TypeError, ValueError):
                    pass

    params_text = str(getattr(info, "parameters", None) or (info.get("parameters", "") if isinstance(info, dict) else ""))
    stops = tuple(
        ln.split(None, 1)[1].strip().strip('"')
        for ln in params_text.splitlines()
        if ln.strip().lower().startswith("stop ")
    )
    modelfile_text = str(getattr(info, "modelfile", None) or (info.get("modelfile", "") if isinstance(info, dict) else ""))
    supports_thinking = "thinking" in raw_caps
    thinking_default = supports_thinking and (".Think" in modelfile_text)

    return ModelCapabilities(
        model_name=model_name,
        installed=True,
        digest=digest,
        size_bytes=size_bytes,
        architecture=arch,
        parameter_size=param_size,
        quantization=quant,
        context_length=ctx_len,
        supports_thinking=supports_thinking,
        thinking_default=thinking_default,
        stop_tokens=stops,
        raw_capabilities=raw_caps,
    )

