from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common_utils import make_openai_client
from openai_cost_utils import normalize_reasoning_effort


@dataclass
class _CompatFunction:
    name: str
    arguments: str

    def model_dump(self) -> Dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}


@dataclass
class _CompatToolCall:
    id: str
    function: _CompatFunction
    type: str = "function"

    def model_dump(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": self.function.model_dump(),
        }


class _CompatMessage:
    def __init__(self, content: str, tool_calls: Optional[List[_CompatToolCall]] = None) -> None:
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls or None

    def model_dump(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [tc.model_dump() for tc in self.tool_calls]
        return data


@dataclass
class _CompatChoice:
    message: _CompatMessage
    finish_reason: str = "stop"
    index: int = 0


class ResponsesChatCompletion:
    def __init__(self, raw_response: Any) -> None:
        self.raw_response = raw_response
        self.id = str(getattr(raw_response, "id", "") or "")
        self.model = str(getattr(raw_response, "model", "") or "")
        self.usage = getattr(raw_response, "usage", None)
        content = _extract_output_text(raw_response)
        tool_calls = _extract_tool_calls(raw_response)
        finish_reason = "tool_calls" if tool_calls else "stop"
        self.choices = [_CompatChoice(_CompatMessage(content, tool_calls), finish_reason=finish_reason)]

    def model_dump(self) -> Dict[str, Any]:
        if hasattr(self.raw_response, "model_dump"):
            data = self.raw_response.model_dump()
        else:
            data = {"id": self.id, "model": self.model}
        data["choices"] = [
            {
                "index": choice.index,
                "finish_reason": choice.finish_reason,
                "message": choice.message.model_dump(),
            }
            for choice in self.choices
        ]
        return data

    def model_dump_json(self) -> str:
        if hasattr(self.raw_response, "model_dump_json"):
            return self.raw_response.model_dump_json()
        return json.dumps(self.model_dump(), ensure_ascii=False)


class _ResponsesCompletions:
    def __init__(self, client: Any) -> None:
        self._client = client

    def create(self, **kwargs: Any) -> ResponsesChatCompletion:
        messages = kwargs.pop("messages")
        model = kwargs.pop("model")

        request: Dict[str, Any] = {"model": model}
        instructions, input_items = _messages_to_initial_responses_input(messages)
        if instructions:
            request["instructions"] = instructions
        request["input"] = input_items

        if not request["input"]:
            request["input"] = [{"role": "user", "content": [{"type": "input_text", "text": ""}]}]

        if "max_completion_tokens" in kwargs:
            request["max_output_tokens"] = kwargs.pop("max_completion_tokens")
        elif "max_tokens" in kwargs:
            request["max_output_tokens"] = kwargs.pop("max_tokens")

        reasoning_effort = normalize_reasoning_effort(kwargs.pop("reasoning_effort", None))
        if reasoning_effort is not None:
            request["reasoning"] = {"effort": reasoning_effort}

        tools = kwargs.pop("tools", None)
        if tools is not None:
            request["tools"] = [_convert_tool_schema(tool) for tool in tools]

        tool_choice = kwargs.pop("tool_choice", None)
        if tool_choice is not None:
            request["tool_choice"] = _convert_tool_choice(tool_choice)

        for key in ("temperature", "top_p", "stream"):
            if key in kwargs and kwargs[key] is not None:
                request[key] = kwargs.pop(key)

        # Keep passthrough support for future runner kwargs that Responses accepts.
        request.update(kwargs)

        raw_response = self._client.responses.create(**request)
        wrapped = ResponsesChatCompletion(raw_response)
        return wrapped


class _ResponsesChat:
    def __init__(self, client: Any) -> None:
        self.completions = _ResponsesCompletions(client)


class ResponsesChatAdapter:
    """Expose a Chat Completions-shaped client backed by Responses API."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self.chat = _ResponsesChat(client)
        self.responses = client.responses


def make_openai_responses_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    api_config: Optional[Path] = None,
) -> ResponsesChatAdapter:
    return ResponsesChatAdapter(
        make_openai_client(api_key=api_key, base_url=base_url, api_config=api_config)
    )


def responses_endpoint_from_base_url(base_url: str) -> str:
    base = (base_url or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
    if not base:
        base = "https://api.openai.com/v1"
    if base.endswith("/responses"):
        return base
    return f"{base}/responses"


def _messages_to_initial_responses_input(messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    instructions: List[str] = []
    non_system: List[Dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "system":
            text = _content_to_plain_text(message.get("content"))
            if text:
                instructions.append(text)
        else:
            non_system.append(message)
    return "\n\n".join(instructions), _messages_to_responses_input(non_system, include_assistant=True)


def _messages_to_responses_input(
    messages: List[Dict[str, Any]],
    *,
    include_assistant: bool,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id:
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": _content_to_plain_text(message.get("content")),
                    }
                )
            continue
        if role == "assistant":
            if not include_assistant:
                continue
            for tool_call in message.get("tool_calls") or []:
                call_id, name, arguments = _tool_call_parts(tool_call)
                if call_id and name:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": call_id,
                            "name": name,
                            "arguments": arguments,
                            "status": "completed",
                        }
                    )
            content = _content_to_plain_text(message.get("content"))
            if content:
                items.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": content}],
                    }
                )
            continue
        if role in {"user", "developer"}:
            items.append(
                {
                    "role": role,
                    "content": _content_to_responses_parts(message.get("content")),
                }
            )
            continue
        if role == "system":
            continue
    return items


def _content_to_responses_parts(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "input_text", "text": _content_to_plain_text(content)}]

    parts: List[Dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            parts.append({"type": "input_text", "text": str(part)})
            continue
        ptype = part.get("type")
        if ptype == "text":
            parts.append({"type": "input_text", "text": str(part.get("text") or "")})
        elif ptype == "image_url":
            image_url = part.get("image_url")
            if isinstance(image_url, dict):
                image_url = image_url.get("url")
            if image_url:
                parts.append({"type": "input_image", "image_url": str(image_url)})
        elif ptype in {"input_text", "input_image"}:
            parts.append(dict(part))
        else:
            text = _content_to_plain_text(part)
            if text:
                parts.append({"type": "input_text", "text": text})
    return parts or [{"type": "input_text", "text": ""}]


def _content_to_plain_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    texts.append(part["text"])
                elif part.get("type") == "image_url":
                    texts.append("[image]")
                elif part.get("type") == "input_image":
                    texts.append("[image]")
            else:
                texts.append(str(part))
        return "\n".join(texts).strip()
    return json.dumps(content, ensure_ascii=False) if isinstance(content, (dict, list)) else str(content)


def _tool_call_parts(tool_call: Any) -> Tuple[str, str, str]:
    if isinstance(tool_call, dict):
        func = tool_call.get("function") or {}
        return (
            str(tool_call.get("id") or ""),
            str(func.get("name") or ""),
            str(func.get("arguments") or "{}"),
        )
    func = getattr(tool_call, "function", None)
    return (
        str(getattr(tool_call, "id", "") or ""),
        str(getattr(func, "name", "") or ""),
        str(getattr(func, "arguments", "") or "{}"),
    )


def _convert_tool_schema(tool: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(tool, dict):
        return tool
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        func = tool["function"]
        converted = {
            "type": "function",
            "name": func.get("name"),
            "description": func.get("description", ""),
            "parameters": func.get("parameters", {"type": "object", "properties": {}}),
        }
        if "strict" in func:
            converted["strict"] = func["strict"]
        return converted
    return dict(tool)


def _convert_tool_choice(tool_choice: Any) -> Any:
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        func = tool_choice.get("function")
        if isinstance(func, dict) and func.get("name"):
            return {"type": "function", "name": func["name"]}
    return tool_choice


def _extract_output_text(resp: Any) -> str:
    output_text = getattr(resp, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    texts: List[str] = []
    for item in getattr(resp, "output", []) or []:
        for part in getattr(item, "content", []) or []:
            text = getattr(part, "text", None)
            if isinstance(text, str):
                texts.append(text)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
    return "\n".join(texts).strip()


def _extract_tool_calls(resp: Any) -> List[_CompatToolCall]:
    tool_calls: List[_CompatToolCall] = []
    for item in getattr(resp, "output", []) or []:
        if getattr(item, "type", None) != "function_call":
            continue
        call_id = str(getattr(item, "call_id", "") or getattr(item, "id", "") or "")
        name = str(getattr(item, "name", "") or "")
        arguments = str(getattr(item, "arguments", "") or "{}")
        if call_id and name:
            tool_calls.append(_CompatToolCall(call_id, _CompatFunction(name, arguments)))
    return tool_calls
