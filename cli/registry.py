"""Single source of truth for models and protocols.

Adding a new model or tweaking a protocol means editing this file only.
The CLI scripts (`prepare.py`, `run.py`, `evaluate.py`) consume these dicts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT: Path = Path(__file__).resolve().parents[1]


DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"


@dataclass(frozen=True)
class ModelSpec:
    """One row in MODEL_REGISTRY.

    `alias` is the canonical name used for slugging output dirs.
    `kind` is "api" (OpenAI-compatible), "gemini" (Gemini-native), or
    "local". `real_id` is the value passed to the runner (`--model` for
    api/gemini; identifies thyme/deepeyes
    for local). `base_url` specifies the API endpoint per-model if needed.
    `ak_file` is a path to an API key file for remote models; local models
    require `model_path`.
    """

    alias: str
    kind: str
    real_id: str
    base_url: str = ""
    ak_file: str = ""
    default_temperature: float = -1.0
    output_alias: str = ""
    default_reasoning_effort: str = ""
    api_transport: str = "chat"
    model_path: str = ""
    extra_aliases: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ProtocolSpec:
    """One row in PROTOCOL_REGISTRY."""

    name: str
    out_subdir: str
    suffix: str
    runner_api: str
    runner_api_responses: str
    runner_thyme: str
    runner_deepeyes: str
    default_max_rounds: int
    default_max_tool_calls: int
    default_task_delay_api: float
    default_task_delay_local: float
    # "" = this protocol has no Gemini-native runner.
    runner_gemini: str = ""
    use_rounds: bool = True


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "gpt-5.4-thinking": ModelSpec(
        alias="gpt-5.4-thinking",
        kind="api",
        real_id="gpt-5.4",
        extra_aliases=("gpt-thinking",),
        base_url=DEFAULT_OPENAI_BASE_URL,
        default_reasoning_effort="high",
        # The official Chat Completions API rejects function tools with
        # reasoning_effort for gpt-5.4, so the thinking variant uses Responses.
        api_transport="responses",
    ),
    "gpt-5.4": ModelSpec(
        alias="gpt-5.4",
        kind="api",
        real_id="gpt-5.4",
        extra_aliases=("gpt", "openai"),
        base_url=DEFAULT_OPENAI_BASE_URL,
        default_reasoning_effort="none",
    ),
    "o4-mini": ModelSpec(
        alias="o4-mini",
        kind="api",
        real_id="o4-mini",
        base_url=DEFAULT_OPENAI_BASE_URL,
    ),
    "gemini-3.1-pro": ModelSpec(
        alias="gemini-3.1-pro",
        kind="gemini",
        real_id="gemini-3.1-pro-preview",
        extra_aliases=("gemini", "gemini-3.1-pro-preview"),
        base_url=DEFAULT_GEMINI_BASE_URL,
    ),
    "gemini-3.1-flash": ModelSpec(
        alias="gemini-3.1-flash",
        kind="gemini",
        real_id="gemini-3.1-flash-lite-preview",
        extra_aliases=("gemini-flash", "gemini-3.1-flash-lite-preview"),
        base_url=DEFAULT_GEMINI_BASE_URL,
    ),
    "qwen3.5-397b-a17b": ModelSpec(
        alias="qwen3.5-397b-a17b",
        kind="api",
        real_id="qwen3.5-397b-a17b",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    ),
    "qwen3.6-plus": ModelSpec(
        alias="qwen3.6-plus",
        kind="api",
        real_id="qwen3.6-plus",
        extra_aliases=("qwen3.6",),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    ),
    "kimi-k2.5": ModelSpec(
        alias="kimi-k2.5",
        kind="api",
        real_id="kimi-k2.5",
        extra_aliases=("kimi",),
        base_url="https://api.moonshot.cn/v1",
        default_temperature=1.0,
    ),
    "thyme": ModelSpec(
        alias="thyme",
        kind="local",
        real_id="thyme",
        model_path=str(REPO_ROOT / "models" / "Thyme-RL"),
    ),
    "deepeyes": ModelSpec(
        alias="deepeyes",
        kind="local",
        real_id="deepeyes",
        model_path=str(REPO_ROOT / "models" / "DeepEyesV2-7B"),
    ),
}


PROTOCOL_REGISTRY: Dict[str, ProtocolSpec] = {
    "tool": ProtocolSpec(
        name="tool",
        out_subdir="tool",
        suffix="_tool_run",
        runner_api="tool/run_tool_openai.py",
        runner_api_responses="tool/run_tool_openai_responses.py",
        runner_thyme="tool/run_tool_thyme.py",
        runner_deepeyes="tool/run_tool_deepeyes.py",
        runner_gemini="tool/run_tool_gemini.py",
        default_max_rounds=15,
        default_max_tool_calls=15,
        default_task_delay_api=0.0,
        default_task_delay_local=0.0,
    ),
    "code": ProtocolSpec(
        name="code",
        out_subdir="code",
        suffix="_code_run",
        runner_api="code/run_general_script_openai.py",
        runner_api_responses="code/run_general_script_openai_responses.py",
        runner_thyme="code/run_general_script_thyme.py",
        runner_deepeyes="code/run_general_script_deepeyes.py",
        runner_gemini="code/run_general_script_gemini.py",
        default_max_rounds=15,
        default_max_tool_calls=15,
        default_task_delay_api=2.0,
        default_task_delay_local=0.5,
    ),
    "tool-search": ProtocolSpec(
        name="tool-search",
        out_subdir="tool_search",
        suffix="_tool_search_run",
        runner_api="tool-search/run_tool_search_openai.py",
        runner_api_responses="tool-search/run_tool_search_openai_responses.py",
        runner_thyme="tool-search/run_tool_search_thyme.py",
        runner_deepeyes="tool-search/run_tool_search_deepeyes.py",
        runner_gemini="tool-search/run_tool_search_gemini.py",
        default_max_rounds=30,
        default_max_tool_calls=30,
        default_task_delay_api=2.0,
        default_task_delay_local=0.0,
    ),
    "direct": ProtocolSpec(
        name="direct",
        out_subdir="direct",
        suffix="_direct_run",
        runner_api="direct/run_direct_openai.py",
        runner_api_responses="direct/run_direct_openai_responses.py",
        runner_thyme="direct/run_direct_thyme.py",
        runner_deepeyes="direct/run_direct_deepeyes.py",
        runner_gemini="direct/run_direct_gemini.py",
        default_max_rounds=0,
        default_max_tool_calls=0,
        default_task_delay_api=0.0,
        default_task_delay_local=0.0,
        use_rounds=False,
    ),
}


def safe_slug(s: str) -> str:
    out = []
    for ch in s:
        out.append(ch if ch.isalnum() or ch in "._-" else "_")
    return "".join(out)


def _build_alias_map() -> Dict[str, str]:
    aliases: Dict[str, str] = {canonical: canonical for canonical in MODEL_REGISTRY}
    for canonical, spec in MODEL_REGISTRY.items():
        for alias in (spec.alias, *spec.extra_aliases):
            previous = aliases.get(alias)
            if previous is not None and previous != canonical:
                raise RuntimeError(
                    f"Duplicate model alias {alias!r}: {previous!r} and {canonical!r}"
                )
            aliases[alias] = canonical
    return aliases


MODEL_ALIASES = _build_alias_map()


def resolve_model(name: str) -> ModelSpec:
    if name in MODEL_REGISTRY:
        return MODEL_REGISTRY[name]
    canonical = MODEL_ALIASES.get(name)
    if canonical is not None:
        return MODEL_REGISTRY[canonical]
    # Unregistered Gemini ids must not fall through to the OpenAI-compatible runner.
    name_l = name.lower()
    if name_l.startswith("gemini"):
        return ModelSpec(alias=name, kind="gemini", real_id=name, base_url=DEFAULT_GEMINI_BASE_URL)
    if name_l.startswith(("gpt-", "o1", "o3", "o4")):
        return ModelSpec(alias=name, kind="api", real_id=name, base_url=DEFAULT_OPENAI_BASE_URL)
    return ModelSpec(alias=name, kind="api", real_id=name)


def resolve_protocol(name: str) -> ProtocolSpec:
    key = name.replace("_", "-")
    if key in PROTOCOL_REGISTRY:
        return PROTOCOL_REGISTRY[key]
    raise KeyError(
        f"Unknown protocol: {name!r}. Known: {sorted(PROTOCOL_REGISTRY)}"
    )


def default_eval_root(protocol: ProtocolSpec) -> Path:
    return REPO_ROOT / "eval_results" / protocol.out_subdir


def default_run_dir(protocol: ProtocolSpec, model: ModelSpec) -> Path:
    return default_eval_root(protocol) / f"{safe_slug(model.output_alias or model.alias)}{protocol.suffix}"


def default_summary_json(protocol: ProtocolSpec, model: ModelSpec) -> Path:
    return default_eval_root(protocol) / f"{safe_slug(model.output_alias or model.alias)}{protocol.suffix.replace('_run', '_summary.json')}"


def default_predictions_jsonl(protocol: ProtocolSpec, model: ModelSpec) -> Path:
    return default_eval_root(protocol) / f"{safe_slug(model.output_alias or model.alias)}{protocol.suffix.replace('_run', '_predictions.jsonl')}"


def list_supported() -> str:
    lines = ["Supported models:"]
    for name, spec in sorted(MODEL_REGISTRY.items()):
        aliases = ",".join(spec.extra_aliases) or "-"
        transport = f"  transport={spec.api_transport}" if spec.kind == "api" else ""
        lines.append(f"  {name}  kind={spec.kind}  real_id={spec.real_id}{transport}  aliases={aliases}")
    lines.append("")
    lines.append("Supported protocols:")
    for name in sorted(PROTOCOL_REGISTRY):
        lines.append(f"  {name}")
    lines.append("")
    lines.append("Note: unregistered Gemini model ids are routed to the native endpoint.")
    return "\n".join(lines)
