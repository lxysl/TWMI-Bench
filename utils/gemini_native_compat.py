#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenAI-shaped client for Gemini native generateContent endpoints."""

from __future__ import annotations

import copy
import hashlib
import json
import mimetypes
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_GEMINI_AK_FILE = ""
GEMINI_THOUGHT_SIGNATURE_ESCAPE_HATCH = "skip_thought_signature_validator"

_DATA_URL_RE = re.compile(r"^data:([^;,]+)?(?:;[^,]*)?;base64,(.*)$", re.IGNORECASE | re.DOTALL)
_DROP_SCHEMA_KEYS = {
    "$defs",
    "$id",
    "$schema",
    "additionalProperties",
    "allOf",
    "anyOf",
    "const",
    "default",
    "definitions",
    "examples",
    "oneOf",
    "patternProperties",
}
_TYPE_MAP = {
    "object": "OBJECT",
    "integer": "INTEGER",
    "number": "NUMBER",
    "string": "STRING",
    "array": "ARRAY",
    "boolean": "BOOLEAN",
    "null": "NULL",
}
_SAFE_SCHEMA_KEYS = {
    "description",
    "enum",
    "format",
    "items",
    "maxItems",
    "maximum",
    "minItems",
    "minimum",
    "nullable",
    "properties",
    "required",
    "type",
}


class GeminiAPIError(RuntimeError):
    """Raised for Gemini HTTP/API failures."""

    def __init__(self, message: str, *, status_code: Optional[int] = None, body: str = "") -> None:
        self.status_code = status_code
        self.body = body
        super().__init__(message)


class _GeminiFunction:
    def __init__(self, *, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments

    def model_dump(self) -> Dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}


class _GeminiToolCall:
    def __init__(self, *, id: str, name: str, arguments: str) -> None:
        self.id = id
        self.type = "function"
        self.function = _GeminiFunction(name=name, arguments=arguments)

    def model_dump(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": self.function.model_dump(),
        }

    def to_openai_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class _GeminiMessage:
    def __init__(
        self,
        *,
        content: str,
        tool_calls: Optional[List[_GeminiToolCall]] = None,
        gemini_parts: Optional[List[Dict[str, Any]]] = None,
        raw_candidate: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls or []
        self._gemini_parts = copy.deepcopy(gemini_parts or [])
        self._gemini_raw_candidate = copy.deepcopy(raw_candidate or {})

    def model_dump(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [tc.model_dump() for tc in self.tool_calls]
        if self._gemini_parts:
            data["_gemini_parts"] = copy.deepcopy(self._gemini_parts)
        if self._gemini_raw_candidate:
            data["_gemini_raw_candidate"] = copy.deepcopy(self._gemini_raw_candidate)
        return data


class _GeminiChoice:
    def __init__(self, *, message: _GeminiMessage, finish_reason: str = "", index: int = 0) -> None:
        self.index = index
        self.message = message
        self.finish_reason = finish_reason

    def model_dump(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "message": self.message.model_dump(),
            "finish_reason": self.finish_reason,
        }


class _GeminiUsage:
    def __init__(self, usage_metadata: Dict[str, Any]) -> None:
        prompt = int(usage_metadata.get("promptTokenCount") or 0)
        candidates = int(usage_metadata.get("candidatesTokenCount") or 0)
        thoughts = int(usage_metadata.get("thoughtsTokenCount") or 0)
        total = int(usage_metadata.get("totalTokenCount") or prompt + candidates + thoughts)
        self.prompt_tokens = prompt
        self.completion_tokens = candidates + thoughts
        self.total_tokens = total
        self.thoughts_tokens = thoughts
        self.candidates_tokens = candidates

    def model_dump(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "thoughts_tokens": self.thoughts_tokens,
            "candidates_tokens": self.candidates_tokens,
        }


class _GeminiResponse:
    def __init__(self, *, response_id: str, model: str, data: Dict[str, Any]) -> None:
        self.id = response_id
        self.model = model
        self._raw_response = copy.deepcopy(data)
        self.usage = _GeminiUsage(data.get("usageMetadata") or {})
        candidate = _first_candidate(data)
        message = _message_from_candidate(candidate, response_id=response_id)
        self.choices = [
            _GeminiChoice(
                message=message,
                finish_reason=str(candidate.get("finishReason") or ""),
                index=int(candidate.get("index") or 0),
            )
        ]

    def model_dump(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "choices": [c.model_dump() for c in self.choices],
            "usage": self.usage.model_dump(),
            "_raw_response": copy.deepcopy(self._raw_response),
        }


def _first_candidate(data: Dict[str, Any]) -> Dict[str, Any]:
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        return candidates[0]
    return {}


def _stable_response_id(data: Dict[str, Any]) -> str:
    explicit = data.get("responseId") or data.get("id")
    if explicit:
        return str(explicit)
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return f"gemini-{digest}"


def _safe_call_id(response_id: str, idx: int, native_id: Any = None) -> str:
    if native_id:
        return str(native_id)
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", response_id).strip("_") or "gemini"
    return f"call_{cleaned}_{idx}"


def _message_from_candidate(candidate: Dict[str, Any], *, response_id: str) -> _GeminiMessage:
    content = candidate.get("content") or {}
    parts_in = content.get("parts") if isinstance(content, dict) else []
    if not isinstance(parts_in, list):
        parts_in = []

    texts: List[str] = []
    tool_calls: List[_GeminiToolCall] = []
    parts_out: List[Dict[str, Any]] = []
    function_call_idx = 0

    for part in parts_in:
        if not isinstance(part, dict):
            continue
        part_copy = copy.deepcopy(part)
        text = part.get("text")
        if isinstance(text, str):
            texts.append(text)
        fc = part.get("functionCall")
        if isinstance(fc, dict):
            call_id = _safe_call_id(response_id, function_call_idx, fc.get("id"))
            fc_copy = copy.deepcopy(fc)
            fc_copy["id"] = call_id
            part_copy["functionCall"] = fc_copy
            args_obj = fc.get("args")
            if not isinstance(args_obj, dict):
                args_obj = {} if args_obj is None else {"value": args_obj}
            tool_calls.append(
                _GeminiToolCall(
                    id=call_id,
                    name=str(fc.get("name") or ""),
                    arguments=json.dumps(args_obj, ensure_ascii=False),
                )
            )
            function_call_idx += 1
        parts_out.append(part_copy)

    return _GeminiMessage(
        content="".join(texts),
        tool_calls=tool_calls,
        gemini_parts=parts_out,
        raw_candidate=candidate,
    )


def _tool_call_id(tc: Any) -> str:
    if isinstance(tc, dict):
        return str(tc.get("id") or "")
    return str(getattr(tc, "id", "") or "")


def _tool_call_name(tc: Any) -> str:
    if isinstance(tc, dict):
        fn = tc.get("function") or {}
        if isinstance(fn, dict):
            return str(fn.get("name") or "")
        return str(getattr(fn, "name", "") or "")
    fn = getattr(tc, "function", None)
    return str(getattr(fn, "name", "") or "")


def _tool_call_arguments(tc: Any) -> Dict[str, Any]:
    if isinstance(tc, dict):
        fn = tc.get("function") or {}
        raw = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", "")
    else:
        fn = getattr(tc, "function", None)
        raw = getattr(fn, "arguments", "")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"arguments": raw}
    return {}


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in {"text", "input_text"} and isinstance(item.get("text"), str):
                    texts.append(item["text"])
                elif isinstance(item.get("text"), str):
                    texts.append(item["text"])
        return "\n".join(t for t in texts if t)
    return "" if content is None else str(content)


def _guess_mime_from_url(url: str) -> str:
    path = urllib.parse.urlparse(url).path
    mime, _ = mimetypes.guess_type(path)
    return mime or "image/png"


def _image_url_to_part(url: str) -> Dict[str, Any]:
    match = _DATA_URL_RE.match(url or "")
    if match:
        mime_type = match.group(1) or "image/png"
        data = match.group(2)
        return {"inlineData": {"mimeType": mime_type, "data": data}}
    return {"fileData": {"mimeType": _guess_mime_from_url(url), "fileUri": url}}


def _openai_content_to_parts(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, str):
        return [{"text": content}] if content else []
    if not isinstance(content, list):
        return [{"text": str(content)}] if content is not None else []

    parts: List[Dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            if item:
                parts.append({"text": item})
            continue
        if not isinstance(item, dict):
            if item is not None:
                parts.append({"text": str(item)})
            continue

        item_type = item.get("type")
        if item_type in {"text", "input_text"}:
            text = item.get("text")
            if text:
                parts.append({"text": str(text)})
        elif item_type in {"image_url", "input_image"}:
            image_url = item.get("image_url")
            if isinstance(image_url, dict):
                url = str(image_url.get("url") or "")
            else:
                url = str(image_url or item.get("url") or "")
            if url:
                parts.append(_image_url_to_part(url))
        elif "functionResponse" in item or "functionCall" in item:
            parts.append(copy.deepcopy(item))
        elif "text" in item and item.get("text"):
            parts.append({"text": str(item["text"])})
    return parts


def _parse_tool_response(content: Any) -> Dict[str, Any]:
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        return {"content": content}
    if isinstance(content, str):
        if content.strip():
            try:
                parsed = json.loads(content)
                return parsed if isinstance(parsed, dict) else {"content": parsed}
            except json.JSONDecodeError:
                return {"content": content}
        return {"content": ""}
    return {"content": content}


def _parts_have_function_response(parts: List[Dict[str, Any]]) -> bool:
    return any(isinstance(p, dict) and "functionResponse" in p for p in parts)


def _append_content(contents: List[Dict[str, Any]], role: str, parts: List[Dict[str, Any]]) -> None:
    clean_parts = [p for p in parts if isinstance(p, dict) and p]
    if not clean_parts:
        return
    has_function_response = _parts_have_function_response(clean_parts)
    can_merge = contents and contents[-1].get("role") == role
    if can_merge and role == "user":
        prev_has_function_response = _parts_have_function_response(contents[-1].get("parts") or [])
        can_merge = prev_has_function_response == has_function_response
    if can_merge:
        contents[-1].setdefault("parts", []).extend(clean_parts)
    else:
        contents.append({"role": role, "parts": clean_parts})


def _replace_thought_signatures(value: Any) -> None:
    if isinstance(value, dict):
        if "thoughtSignature" in value:
            value["thoughtSignature"] = GEMINI_THOUGHT_SIGNATURE_ESCAPE_HATCH
        for child in value.values():
            _replace_thought_signatures(child)
    elif isinstance(value, list):
        for child in value:
            _replace_thought_signatures(child)


def _sanitize_contents_for_send(contents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sanitized = copy.deepcopy(contents)
    _replace_thought_signatures(sanitized)
    return sanitized


def _assistant_parts_from_message(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_parts = msg.get("_gemini_parts")
    if isinstance(raw_parts, list) and raw_parts:
        return copy.deepcopy(raw_parts)

    parts = _openai_content_to_parts(msg.get("content"))
    for tc in msg.get("tool_calls") or []:
        name = _tool_call_name(tc)
        if not name:
            continue
        fc: Dict[str, Any] = {
            "name": name,
            "args": _tool_call_arguments(tc),
        }
        call_id = _tool_call_id(tc)
        if call_id:
            fc["id"] = call_id
        parts.append({"functionCall": fc})
    return parts


def _openai_messages_to_gemini(
    messages: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    system_texts: List[str] = []
    contents: List[Dict[str, Any]] = []
    tool_id_to_name: Dict[str, str] = {}

    for raw_msg in messages:
        if not isinstance(raw_msg, dict):
            continue
        role = str(raw_msg.get("role") or "")
        if role == "system":
            text = _content_to_text(raw_msg.get("content"))
            if text:
                system_texts.append(text)
            continue

        if role in {"assistant", "model"}:
            for tc in raw_msg.get("tool_calls") or []:
                call_id = _tool_call_id(tc)
                name = _tool_call_name(tc)
                if call_id and name:
                    tool_id_to_name[call_id] = name
            _append_content(contents, "model", _assistant_parts_from_message(raw_msg))
            continue

        if role == "tool":
            tool_call_id = str(raw_msg.get("tool_call_id") or raw_msg.get("id") or "")
            name = str(raw_msg.get("name") or tool_id_to_name.get(tool_call_id) or "tool_response")
            fr: Dict[str, Any] = {
                "name": name,
                "response": _parse_tool_response(raw_msg.get("content")),
            }
            if tool_call_id:
                fr["id"] = tool_call_id
            _append_content(contents, "user", [{"functionResponse": fr}])
            continue

        # Gemini only accepts user/model roles in contents. Unknown OpenAI roles
        # are safest as user text.
        _append_content(contents, "user", _openai_content_to_parts(raw_msg.get("content")))

    system_instruction = None
    if system_texts:
        system_instruction = {"parts": [{"text": "\n\n".join(system_texts)}]}
    return system_instruction, contents


def _pick_schema_variant(schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for key in ("anyOf", "oneOf", "allOf"):
        variants = schema.get(key)
        if not isinstance(variants, list):
            continue
        for variant in variants:
            if not isinstance(variant, dict):
                continue
            t = variant.get("type")
            if t == "null" or (isinstance(t, list) and set(t) <= {"null"}):
                continue
            return variant
    return None


def _normalize_schema_type(value: Any) -> Optional[str]:
    if isinstance(value, list):
        selected = None
        nullable = False
        for item in value:
            if item == "null":
                nullable = True
                continue
            if selected is None:
                selected = item
        value = selected
        if value is None and nullable:
            return None
    if not isinstance(value, str):
        return None
    upper = _TYPE_MAP.get(value.lower(), value.upper())
    return None if upper == "NULL" else upper


def sanitize_schema_for_gemini(schema: Any) -> Dict[str, Any]:
    """Return a Gemini-compatible subset of an OpenAI/JSON Schema object."""

    if not isinstance(schema, dict):
        return {"type": "OBJECT", "properties": {}}

    src = copy.deepcopy(schema)
    variant = _pick_schema_variant(src)
    has_base_shape = any(key in src for key in ("type", "properties", "items", "enum"))
    if variant is not None and not has_base_shape:
        merged = copy.deepcopy(variant)
        for key in ("description", "title"):
            if key in src and key not in merged:
                merged[key] = src[key]
        src = merged

    out: Dict[str, Any] = {}
    schema_type = _normalize_schema_type(src.get("type"))
    if schema_type:
        out["type"] = schema_type
    elif "properties" in src:
        out["type"] = "OBJECT"
    elif "items" in src:
        out["type"] = "ARRAY"

    for key, value in src.items():
        if key in _DROP_SCHEMA_KEYS or key == "type":
            continue
        if key == "properties":
            if isinstance(value, dict):
                props: Dict[str, Any] = {}
                for prop_name, prop_schema in value.items():
                    if isinstance(prop_name, str):
                        props[prop_name] = sanitize_schema_for_gemini(prop_schema)
                out["properties"] = props
            continue
        if key == "items":
            out["items"] = sanitize_schema_for_gemini(value)
            continue
        if key == "required":
            if isinstance(value, list):
                out["required"] = [str(x) for x in value if isinstance(x, str)]
            continue
        if key == "title":
            # Gemini Schema does not need JSON Schema titles; keep descriptions.
            continue
        if key in _SAFE_SCHEMA_KEYS:
            out[key] = copy.deepcopy(value)

    if out.get("type") == "OBJECT":
        out.setdefault("properties", {})
    if out.get("type") == "ARRAY":
        out.setdefault("items", {"type": "STRING"})
    if "type" not in out:
        out["type"] = "OBJECT"
        out.setdefault("properties", {})
    return out


def _openai_tools_to_gemini(tools: Optional[List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    declarations: List[Dict[str, Any]] = []
    names: List[str] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if tool.get("type") == "function" else tool.get("function")
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "")
        if not name:
            continue
        decl: Dict[str, Any] = {
            "name": name,
            "description": str(fn.get("description") or ""),
            "parameters": sanitize_schema_for_gemini(fn.get("parameters") or {"type": "object", "properties": {}}),
        }
        declarations.append(decl)
        names.append(name)
    if not declarations:
        return [], []
    return [{"functionDeclarations": declarations}], names


def _tool_choice_disables_tools(tool_choice: Any) -> bool:
    if tool_choice is None:
        return False
    if isinstance(tool_choice, str):
        return tool_choice.lower() in {"none", "disabled"}
    return False


def _allowed_names_from_tool_choice(tool_choice: Any, default_names: List[str]) -> List[str]:
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function") or {}
        if isinstance(fn, dict) and fn.get("name"):
            return [str(fn["name"])]
    return default_names


def _build_generation_config(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    config: Dict[str, Any] = {}
    max_tokens = kwargs.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = kwargs.get("max_tokens")
    if max_tokens is not None:
        config["maxOutputTokens"] = int(max_tokens)
    if kwargs.get("temperature") is not None:
        config["temperature"] = float(kwargs["temperature"])
    if kwargs.get("top_p") is not None:
        config["topP"] = float(kwargs["top_p"])
    # thinking_config: {"thinkingLevel": "HIGH"/"MEDIUM"/"LOW"/"MINIMAL"}
    thinking_config = kwargs.get("thinking_config")
    if isinstance(thinking_config, dict):
        config["thinkingConfig"] = thinking_config
    return config


class _GeminiCompletions:
    def __init__(self, owner: "_GeminiClient") -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> _GeminiResponse:
        return self._owner._create_completion(**kwargs)


class _GeminiChat:
    def __init__(self, owner: "_GeminiClient") -> None:
        self.completions = _GeminiCompletions(owner)


class _GeminiClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        timeout: float = 600,
        function_mode: str = "ANY",
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.function_mode = (function_mode or "ANY").upper()
        self.chat = _GeminiChat(self)

    def _endpoint(self, model: str) -> str:
        base = self.base_url.rstrip("/")
        quoted = urllib.parse.quote(model, safe="")
        if base.endswith("/v1beta"):
            return f"{base}/models/{quoted}:generateContent"
        return f"{base}/v1beta/models/{quoted}:generateContent"

    def _create_completion(self, **kwargs: Any) -> _GeminiResponse:
        model = str(kwargs.get("model") or "")
        if not model:
            raise ValueError("Gemini completion requires model")
        messages = kwargs.get("messages") or []
        if not isinstance(messages, list):
            raise TypeError("messages must be a list")

        system_instruction, contents = _openai_messages_to_gemini(messages)
        payload: Dict[str, Any] = {"contents": _sanitize_contents_for_send(contents)}
        if system_instruction:
            payload["systemInstruction"] = system_instruction
        generation_config = _build_generation_config(kwargs)
        if generation_config:
            payload["generationConfig"] = generation_config

        tools, tool_names = _openai_tools_to_gemini(kwargs.get("tools"))
        tool_choice = kwargs.get("tool_choice")
        if tools and not _tool_choice_disables_tools(tool_choice):
            payload["tools"] = tools
            mode = os.environ.get("GEMINI_FUNCTION_MODE", self.function_mode).upper()
            function_config: Dict[str, Any] = {"mode": mode}
            allowed = _allowed_names_from_tool_choice(tool_choice, tool_names)
            if mode == "ANY" and allowed:
                function_config["allowedFunctionNames"] = allowed
            elif mode == "AUTO" and isinstance(tool_choice, dict) and allowed:
                function_config["allowedFunctionNames"] = allowed
            payload["toolConfig"] = {"functionCallingConfig": function_config}

        data = self._post_json(self._endpoint(model), payload)
        response_id = _stable_response_id(data)
        return _GeminiResponse(response_id=response_id, model=model, data=data)

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "agentic-mme-gemini-native/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                status = getattr(resp, "status", 200)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            raise GeminiAPIError(
                f"Gemini API HTTP {e.code}: {raw[:1000]}",
                status_code=e.code,
                body=raw,
            ) from e
        except (urllib.error.URLError, TimeoutError, socket.timeout) as e:
            raise GeminiAPIError(
                f"Gemini API connection/timeout error: {e}",
                status_code=None,
                body=str(e),
            ) from e

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise GeminiAPIError(
                f"Gemini API returned non-JSON response HTTP {status}: {raw[:1000]}",
                status_code=status,
                body=raw,
            ) from e
        if isinstance(data, dict) and data.get("error"):
            raise GeminiAPIError(
                f"Gemini API error: {json.dumps(data['error'], ensure_ascii=False)[:1000]}",
                status_code=status,
                body=raw,
            )
        if not isinstance(data, dict):
            raise GeminiAPIError(
                f"Gemini API returned unexpected JSON type: {type(data).__name__}",
                status_code=status,
                body=raw,
            )
        return data


def make_gemini_client(
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    api_config: Optional[Path] = None,
    ak_file: Optional[str] = None,
    timeout: float = 600,
    function_mode: str = "ANY",
) -> _GeminiClient:
    if api_config is not None and api_config.exists():
        cfg = json.loads(api_config.read_text(encoding="utf-8"))
        api_key = api_key or cfg.get("api_key") or cfg.get("key")
        base_url = base_url or cfg.get("base_url")
        ak_file = ak_file or cfg.get("ak_file")
        timeout = float(cfg.get("timeout", timeout))
        function_mode = str(cfg.get("function_mode", function_mode))

    if not api_key and ak_file:
        ak_path = Path(ak_file).expanduser()
        if ak_path.is_file():
            api_key = ak_path.read_text(encoding="utf-8").strip()
    if not api_key:
        default_ak = Path(DEFAULT_GEMINI_AK_FILE)
        if default_ak.is_file():
            api_key = default_ak.read_text(encoding="utf-8").strip()

    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    base_url = base_url or os.environ.get("GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL

    if not api_key:
        raise RuntimeError(
            "Missing Gemini API key. Provide --api_key / --api_config / --ak_file "
            f"or create {DEFAULT_GEMINI_AK_FILE}."
        )

    os.environ["GEMINI_BASE_URL"] = base_url
    return _GeminiClient(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        function_mode=function_mode,
    )
