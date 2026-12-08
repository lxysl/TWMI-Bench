from __future__ import annotations

from typing import Any, Dict, List, Optional


def is_openai_reasoning_model(model: str) -> bool:
    name = (model or "").lower()
    return name.startswith(("o1", "o3", "o4", "gpt-5"))


def normalize_reasoning_effort(reasoning_effort: Optional[str]) -> Optional[str]:
    if reasoning_effort is None:
        return None
    effort = reasoning_effort.strip().lower()
    if not effort or effort in {"api-default", "default", "omit"}:
        return None
    return effort


def build_chat_completion_kwargs(
    *,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_completion_tokens: int,
    reasoning_effort: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"model": model, "messages": messages}

    if is_openai_reasoning_model(model):
        kwargs["max_completion_tokens"] = max_completion_tokens
        normalized_effort = normalize_reasoning_effort(reasoning_effort)
        if normalized_effort is not None:
            kwargs["reasoning_effort"] = normalized_effort
    else:
        kwargs["temperature"] = temperature
        kwargs["max_tokens"] = max_completion_tokens

    if tools is not None:
        kwargs["tools"] = tools
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
    return kwargs


def extract_response_usage(resp: Any) -> Dict[str, int]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0) or 0)
    completion_tokens = int(
        getattr(usage, "completion_tokens", 0) or getattr(usage, "output_tokens", 0) or 0
    )
    total_tokens = int(getattr(usage, "total_tokens", 0) or prompt_tokens + completion_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def add_usage(usage: Dict[str, int], resp: Any) -> Dict[str, int]:
    item = extract_response_usage(resp)
    usage["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0) + item["prompt_tokens"]
    usage["completion_tokens"] = int(usage.get("completion_tokens", 0) or 0) + item["completion_tokens"]
    usage["total_tokens"] = int(usage.get("total_tokens", 0) or 0) + item["total_tokens"]
    return item
