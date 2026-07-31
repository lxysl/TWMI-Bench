#!/usr/bin/env python3
"""Batch-request LLMs with JSONL input, optional images, and prompt templates.

Supported API styles:
  - openai-chat
  - openai-responses
  - gemini-generate
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional
from urllib.parse import urlparse

import requests
from PIL import Image


DEFAULT_OPENAI_CHAT_ENDPOINT = "https://api.openai.com/v1/chat/completions"
DEFAULT_OPENAI_RESPONSES_ENDPOINT = "https://api.openai.com/v1/responses"
DEFAULT_GEMINI_ENDPOINT_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MAX_REQUEST_CHARS = 5_500_000
DEFAULT_MAX_IMAGE_REF_CHARS = 5_000_000
COMPRESSION_PROFILES: list[tuple[Optional[int], Optional[int], str]] = [
    (None, None, "orig"),
    (2400, 95, "jpeg_q95_2400"),
    (2048, 90, "jpeg_q90_2048"),
    (1600, 85, "jpeg_q85_1600"),
    (1280, 80, "jpeg_q80_1280"),
    (1024, 75, "jpeg_q75_1024"),
    (896, 70, "jpeg_q70_896"),
    (768, 65, "jpeg_q65_768"),
    (640, 60, "jpeg_q60_640"),
]

DEFAULT_ID_FIELDS = [
    "id",
    "sample_id",
    "sampleId",
    "case_id",
    "caseId",
    "pair_id",
    "pairId",
    "question_id",
    "questionId",
]
DEFAULT_IMAGE_FIELDS = [
    "images",
    "image_list",
    "imageList",
    "image_paths",
    "imagePaths",
    "image_path",
    "imagePath",
    "image",
]
DEFAULT_IMAGE_ITEM_KEYS = [
    "image_path",
    "imagePath",
    "path",
    "file_path",
    "filePath",
    "file",
    "image",
    "image_url",
    "imageUrl",
    "url",
]


@dataclass(frozen=True)
class ImageInput:
    original: str
    resolved: str
    is_local: bool
    mime_type: str


@dataclass(frozen=True)
class Sample:
    row_index: int
    source_line: int
    sample_id: str
    record: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch request OpenAI or Gemini APIs with JSONL input."
    )
    parser.add_argument("--input-jsonl", required=True, help="Input JSONL path")
    parser.add_argument("--output-jsonl", required=True, help="Output JSONL path")
    parser.add_argument("--prompt", help="User prompt template text")
    parser.add_argument("--prompt-file", help="Path to user prompt template")
    parser.add_argument("--system-prompt", help="Optional system prompt text")
    parser.add_argument("--system-prompt-file", help="Optional system prompt file")
    parser.add_argument(
        "--api",
        choices=["openai-chat", "openai-responses", "gemini-generate"],
        required=True,
        help="Request protocol style",
    )
    parser.add_argument("--model", required=True, help="Model id")
    parser.add_argument("--endpoint", help="Explicit endpoint override")
    parser.add_argument("--ak", help="AK token")
    parser.add_argument("--ak-file", help="Path to AK token file")
    parser.add_argument(
        "--id-field",
        action="append",
        default=[],
        help="Record field used as sample id. Can be repeated, supports dotted paths like meta.case_id",
    )
    parser.add_argument(
        "--image-field",
        action="append",
        default=[],
        help="Record field containing image paths. Can be repeated, supports dotted paths like images",
    )
    parser.add_argument(
        "--image-root",
        help="Base directory for resolving relative image paths. Defaults to input JSONL directory",
    )
    parser.add_argument(
        "--image-detail",
        choices=["auto", "low", "high"],
        default="auto",
        help="OpenAI-style image detail flag. Ignored for Gemini.",
    )
    parser.add_argument("--start-index", type=int, default=0, help="0-based record offset after filtering blanks")
    parser.add_argument("--limit", type=int, help="Maximum records to process")
    parser.add_argument("--concurrency", type=int, default=1, help="Worker threads")
    parser.add_argument("--timeout-seconds", type=int, default=120, help="Per-request timeout")
    parser.add_argument("--retries", type=int, default=2, help="Retries for transient failures")
    parser.add_argument("--retry-backoff", type=float, default=1.0, help="Base backoff seconds")
    parser.add_argument("--sleep-seconds", type=float, default=0.0, help="Sleep after each processed sample")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens or max output tokens")
    parser.add_argument(
        "--max-request-chars",
        type=int,
        default=DEFAULT_MAX_REQUEST_CHARS,
        help="Max serialized payload chars before auto-compression. <=0 disables budget check.",
    )
    parser.add_argument(
        "--max-image-ref-chars",
        type=int,
        default=DEFAULT_MAX_IMAGE_REF_CHARS,
        help="Max chars per encoded image reference. <=0 disables per-image check.",
    )
    parser.add_argument(
        "--disable-auto-compress",
        action="store_true",
        help="Disable adaptive image compression for large local images",
    )
    parser.add_argument("--temperature", type=float, help="Optional temperature")
    parser.add_argument("--top-p", type=float, help="Optional top-p")
    parser.add_argument(
        "--header",
        action="append",
        default=[],
        help='Extra request header, format: "Key: Value". Can be repeated.',
    )
    parser.add_argument("--extra-body-json", help="Extra JSON object merged into every request body")
    parser.add_argument("--extra-body-file", help="Path to JSON file merged into every request body")
    parser.add_argument("--save-prompt", action="store_true", help="Store rendered prompt text in output")
    parser.add_argument("--save-raw-response", action="store_true", help="Store full raw response JSON in output")
    parser.add_argument("--no-resume", action="store_true", help="Do not skip existing successful rows")
    parser.add_argument("--progress-every", type=int, default=10, help="Print progress every N processed rows")
    parser.add_argument("--flush-every", type=int, default=1, help="Flush output files every N appends")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render the first selected sample and print request summary without sending requests",
    )
    return parser.parse_args()


def choose_endpoint(api: str, model: str, endpoint_override: Optional[str]) -> str:
    if endpoint_override:
        return endpoint_override
    if api == "openai-chat":
        return DEFAULT_OPENAI_CHAT_ENDPOINT
    if api == "openai-responses":
        return DEFAULT_OPENAI_RESPONSES_ENDPOINT
    return DEFAULT_GEMINI_ENDPOINT_TEMPLATE.format(model=model)


def choose_endpoint_candidates(api_url: str) -> list[str]:
    ordered = [api_url]
    if api_url.endswith("/chat/completions") and "/v1/" not in api_url:
        fallback = api_url.replace("/chat/completions", "/v1/chat/completions")
        if fallback not in ordered:
            ordered.append(fallback)
    return ordered


def read_text_arg(text: Optional[str], path: Optional[str], *, name: str, required: bool = False) -> str:
    if text and path:
        raise SystemExit(f"Use only one of --{name} or --{name}-file.")
    if path:
        return Path(path).read_text(encoding="utf-8").strip()
    if text:
        return text.strip()
    if required:
        raise SystemExit(f"Missing --{name} or --{name}-file.")
    return ""


def read_ak(args: argparse.Namespace) -> str:
    if args.ak:
        return args.ak.strip()
    if args.ak_file:
        return Path(args.ak_file).read_text(encoding="utf-8").strip()
    env_names = (
        ("GEMINI_API_KEY", "GOOGLE_API_KEY")
        if args.api == "gemini-generate"
        else ("OPENAI_API_KEY",)
    )
    for env_name in env_names:
        env_ak = os.getenv(env_name)
        if env_ak:
            return env_ak.strip()
    raise SystemExit(
        "Missing API key. Provide --ak or --ak-file, or set " + " / ".join(env_names) + "."
    )


def read_extra_body(args: argparse.Namespace) -> dict[str, Any]:
    if args.extra_body_json and args.extra_body_file:
        raise SystemExit("Use only one of --extra-body-json or --extra-body-file.")
    raw = None
    if args.extra_body_file:
        raw = Path(args.extra_body_file).read_text(encoding="utf-8")
    elif args.extra_body_json:
        raw = args.extra_body_json
    if raw is None:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Failed to parse extra request body JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SystemExit("Extra request body must be a JSON object.")
    return parsed


def parse_headers(raw_headers: list[str]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw in raw_headers:
        if ":" not in raw:
            raise SystemExit(f'Invalid --header value: "{raw}". Expected "Key: Value".')
        key, value = raw.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise SystemExit(f'Invalid --header value: "{raw}". Header key is empty.')
        headers[key] = value
    return headers


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as file_obj:
        for line_number, line in enumerate(file_obj, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object on line {line_number} of {path}")
            yield line_number, record


def parse_path_tokens(path: str) -> list[str]:
    tokens: list[str] = []
    for chunk in path.split("."):
        parts = re.findall(r"[^\[\]]+|\[\d+\]", chunk)
        for part in parts:
            if part.startswith("[") and part.endswith("]"):
                tokens.append(part[1:-1])
            else:
                tokens.append(part)
    return [token for token in tokens if token != ""]


def resolve_value(obj: Any, path: str) -> Any:
    current = obj
    for token in parse_path_tokens(path):
        if isinstance(current, dict):
            if token not in current:
                raise KeyError(path)
            current = current[token]
            continue
        if isinstance(current, list):
            try:
                index = int(token)
            except ValueError as exc:
                raise KeyError(path) from exc
            if index < 0 or index >= len(current):
                raise KeyError(path)
            current = current[index]
            continue
        raise KeyError(path)
    return current


def value_to_prompt_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def detect_sample_id(record: dict[str, Any], row_index: int, source_line: int, id_fields: list[str]) -> str:
    for field in id_fields + DEFAULT_ID_FIELDS:
        try:
            value = resolve_value(record, field)
        except KeyError:
            continue
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return f"line_{source_line:06d}_row_{row_index:06d}"


def render_prompt(template: str, *, sample: Sample) -> str:
    pattern = re.compile(r"{{\s*([^{}]+?)\s*}}")
    matches = list(pattern.finditer(template))
    if not matches:
        record_json = json.dumps(sample.record, ensure_ascii=False, indent=2)
        return "\n\n".join(
            [
                template.strip(),
                "Record JSON:",
                f"```json\n{record_json}\n```",
            ]
        ).strip()

    def replacement(match: re.Match[str]) -> str:
        raw_key = match.group(1).strip()
        key = raw_key.lower()
        if key in {"_row_json", "row_json"}:
            return json.dumps(sample.record, ensure_ascii=False)
        if key in {"_row_json_pretty", "row_json_pretty"}:
            return json.dumps(sample.record, ensure_ascii=False, indent=2)
        if key in {"_sample_id", "sample_id"}:
            return sample.sample_id
        if key in {"_source_line", "source_line"}:
            return str(sample.source_line)
        if key in {"_index0", "index0"}:
            return str(sample.row_index)
        if key in {"_index1", "index1"}:
            return str(sample.row_index + 1)
        try:
            value = resolve_value(sample.record, raw_key)
        except KeyError:
            return ""
        return value_to_prompt_text(value)

    return pattern.sub(replacement, template).strip()


def append_jsonl(path: Path, record: dict[str, Any], lock: threading.Lock, flush_every: int, counter: list[int]) -> None:
    payload = json.dumps(record, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        with path.open("a", encoding="utf-8") as file_obj:
            file_obj.write(payload + "\n")
            counter[0] += 1
            if flush_every <= 1 or counter[0] % flush_every == 0:
                file_obj.flush()


def make_error_path(output_path: Path) -> Path:
    if output_path.suffix:
        return output_path.with_name(f"{output_path.stem}.errors{output_path.suffix}")
    return output_path.with_name(f"{output_path.name}.errors.jsonl")


def load_completed_source_lines(path: Path) -> set[int]:
    completed: set[int] = set()
    if not path.is_file():
        return completed
    with path.open("r", encoding="utf-8") as file_obj:
        for line_number, line in enumerate(file_obj, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                print(f"[warn] skipping invalid JSONL line {line_number} in {path}")
                continue
            value = record.get("source_line")
            if isinstance(value, int):
                completed.add(value)
    return completed


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def is_probable_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://") or value.startswith("data:")


def guess_mime_from_url(url: str) -> str:
    mime_type, _ = mimetypes.guess_type(urlparse(url).path)
    return mime_type or "image/jpeg"


def resolve_local_path(raw_path: str, *, source_jsonl_path: Path, image_root: Optional[Path]) -> Path:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    if image_root is not None:
        return (image_root / candidate).resolve()
    return (source_jsonl_path.parent / candidate).resolve()


def normalize_image_input(raw_value: str, *, source_jsonl_path: Path, image_root: Optional[Path]) -> ImageInput:
    if is_probable_url(raw_value):
        return ImageInput(
            original=raw_value,
            resolved=raw_value,
            is_local=not (raw_value.startswith("http://") or raw_value.startswith("https://")),
            mime_type=guess_mime_from_url(raw_value),
        )

    local_path = resolve_local_path(raw_value, source_jsonl_path=source_jsonl_path, image_root=image_root)
    if not local_path.is_file():
        raise FileNotFoundError(f"Image file not found: {local_path}")
    mime_type, _ = mimetypes.guess_type(str(local_path))
    return ImageInput(
        original=raw_value,
        resolved=str(local_path),
        is_local=True,
        mime_type=mime_type or "image/jpeg",
    )


def collect_image_inputs_from_value(
    value: Any,
    *,
    source_jsonl_path: Path,
    image_root: Optional[Path],
) -> list[ImageInput]:
    collected: list[ImageInput] = []

    if value is None:
        return collected
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            collected.append(
                normalize_image_input(
                    stripped,
                    source_jsonl_path=source_jsonl_path,
                    image_root=image_root,
                )
            )
        return collected
    if isinstance(value, list):
        for item in value:
            collected.extend(
                collect_image_inputs_from_value(
                    item,
                    source_jsonl_path=source_jsonl_path,
                    image_root=image_root,
                )
            )
        return collected
    if isinstance(value, dict):
        for key in DEFAULT_IMAGE_ITEM_KEYS:
            if key in value:
                collected.extend(
                    collect_image_inputs_from_value(
                        value[key],
                        source_jsonl_path=source_jsonl_path,
                        image_root=image_root,
                    )
                )
                return collected
        return collected
    return collected


def dedupe_images(images: Iterable[ImageInput]) -> list[ImageInput]:
    deduped: list[ImageInput] = []
    seen: set[str] = set()
    for image in images:
        if image.resolved in seen:
            continue
        seen.add(image.resolved)
        deduped.append(image)
    return deduped


def detect_images_for_record(
    record: dict[str, Any],
    *,
    image_fields: list[str],
    source_jsonl_path: Path,
    image_root: Optional[Path],
) -> list[ImageInput]:
    collected: list[ImageInput] = []
    search_fields = image_fields or DEFAULT_IMAGE_FIELDS
    for field in search_fields:
        try:
            value = resolve_value(record, field)
        except KeyError:
            continue
        collected.extend(
            collect_image_inputs_from_value(
                value,
                source_jsonl_path=source_jsonl_path,
                image_root=image_root,
            )
        )
    return dedupe_images(collected)


def read_image_as_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    if not mime_type:
        mime_type = "image/jpeg"
    return f"data:{mime_type};base64,{base64.b64encode(image_path.read_bytes()).decode('utf-8')}"


def read_image_as_data_url_compressed(image_path: Path, max_side: int, quality: int) -> str:
    with Image.open(image_path) as img:
        img = img.convert("RGBA") if img.mode in ("LA", "RGBA", "P") else img.convert("RGB")
        if img.mode == "RGBA":
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1])
            img = background
        else:
            img = img.convert("RGB")

        width, height = img.size
        longest = max(width, height)
        if longest > max_side:
            scale = max_side / float(longest)
            resized = (max(1, int(width * scale)), max(1, int(height * scale)))
            img = img.resize(resized, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality, optimize=True)
        return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"


def payload_char_count(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def build_openai_chat_payload(
    *,
    model: str,
    user_prompt: str,
    system_prompt: str,
    image_refs: list[str],
    max_tokens: int,
    temperature: Optional[float],
    top_p: Optional[float],
    image_detail: str,
) -> dict[str, Any]:
    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    for ref in image_refs:
        image_payload: dict[str, Any] = {"url": ref}
        if image_detail != "auto":
            image_payload["detail"] = image_detail
        user_content.append({"type": "image_url", "image_url": image_payload})

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_content})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    return payload


def build_openai_responses_payload(
    *,
    model: str,
    user_prompt: str,
    system_prompt: str,
    image_refs: list[str],
    max_tokens: int,
    temperature: Optional[float],
    top_p: Optional[float],
    image_detail: str,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "input_text", "text": user_prompt}]
    for ref in image_refs:
        image_item: dict[str, Any] = {"type": "input_image", "image_url": ref}
        if image_detail != "auto":
            image_item["detail"] = image_detail
        content.append(image_item)

    payload: dict[str, Any] = {
        "model": model,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": max_tokens,
    }
    if system_prompt:
        payload["instructions"] = system_prompt
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    return payload


def build_gemini_payload(
    *,
    user_prompt: str,
    system_prompt: str,
    image_refs: list[str],
    max_tokens: int,
    temperature: Optional[float],
    top_p: Optional[float],
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [{"text": user_prompt}]
    for ref in image_refs:
        if ref.startswith("data:"):
            header, data = ref.split(",", 1)
            mime_type = header.split(";")[0].split(":", 1)[1]
            parts.append(
                {
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": data,
                    }
                }
            )
        else:
            parts.append(
                {
                    "fileData": {
                        "mimeType": guess_mime_from_url(ref),
                        "fileUri": ref,
                    }
                }
            )

    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    if system_prompt:
        payload["systemInstruction"] = {"role": "system", "parts": [{"text": system_prompt}]}
    if temperature is not None:
        payload["generationConfig"]["temperature"] = temperature
    if top_p is not None:
        payload["generationConfig"]["topP"] = top_p
    return payload


def build_payload(
    *,
    api: str,
    model: str,
    user_prompt: str,
    system_prompt: str,
    image_refs: list[str],
    max_tokens: int,
    temperature: Optional[float],
    top_p: Optional[float],
    image_detail: str,
) -> dict[str, Any]:
    if api == "openai-chat":
        return build_openai_chat_payload(
            model=model,
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            image_refs=image_refs,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            image_detail=image_detail,
        )
    if api == "openai-responses":
        return build_openai_responses_payload(
            model=model,
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            image_refs=image_refs,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            image_detail=image_detail,
        )
    return build_gemini_payload(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        image_refs=image_refs,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )


def build_payload_under_budget(
    *,
    api: str,
    model: str,
    user_prompt: str,
    system_prompt: str,
    images: list[ImageInput],
    max_tokens: int,
    temperature: Optional[float],
    top_p: Optional[float],
    image_detail: str,
    max_request_chars: int,
    max_image_ref_chars: int,
    disable_auto_compress: bool,
) -> tuple[dict[str, Any], list[str], str, int]:
    profiles = [COMPRESSION_PROFILES[0]] if disable_auto_compress else COMPRESSION_PROFILES
    last_payload_chars = -1
    last_profile_name = "unknown"

    for max_side, quality, profile_name in profiles:
        image_refs: list[str] = []
        for image in images:
            if image.is_local and not is_probable_url(image.resolved):
                local_path = Path(image.resolved)
                if max_side is None or quality is None:
                    image_refs.append(read_image_as_data_url(local_path))
                else:
                    image_refs.append(
                        read_image_as_data_url_compressed(
                            local_path,
                            max_side=max_side,
                            quality=quality,
                        )
                    )
            else:
                image_refs.append(image.resolved)

        payload = build_payload(
            api=api,
            model=model,
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            image_refs=image_refs,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            image_detail=image_detail,
        )
        payload_chars = payload_char_count(payload)
        last_payload_chars = payload_chars
        last_profile_name = profile_name

        total_ok = max_request_chars <= 0 or payload_chars <= max_request_chars
        per_image_ok = max_image_ref_chars <= 0 or all(len(ref) <= max_image_ref_chars for ref in image_refs)
        if total_ok and per_image_ok:
            return payload, image_refs, profile_name, payload_chars

    raise RuntimeError(
        f"payload_too_large chars={last_payload_chars} limit={max_request_chars} "
        f"max_image_ref_chars={max_image_ref_chars} after profile={last_profile_name}"
    )


def post_json(
    *,
    endpoint: str,
    ak: str,
    payload: dict[str, Any],
    timeout_seconds: int,
    extra_headers: dict[str, str],
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {ak}",
        "Content-Type": "application/json",
    }
    headers.update(extra_headers)

    response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_seconds)
    body_text = response.text
    try:
        body = response.json()
    except Exception:
        body = None

    if response.status_code >= 400:
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            err = body["error"]
            raise RuntimeError(
                f"{endpoint} failed: status={response.status_code} code={err.get('code')} message={err.get('message')}"
            )
        raise RuntimeError(f"{endpoint} failed: status={response.status_code} body={body_text[:800]}")

    if isinstance(body, dict) and body.get("success") is False:
        raise RuntimeError(f"{endpoint} platform error: {json.dumps(body, ensure_ascii=False)}")
    if not isinstance(body, dict):
        raise RuntimeError(f"{endpoint} returned non-json response: {body_text[:800]}")
    return body


def extract_output_text(result: dict[str, Any]) -> str:
    choices = result.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            texts = [part.get("text") for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)]
            if texts:
                return "\n".join(texts).strip()

    output = result.get("output")
    if isinstance(output, list):
        texts: list[str] = []
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for part in item.get("content", []):
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        if texts:
            return "\n".join(texts).strip()

    candidates = result.get("candidates")
    if isinstance(candidates, list) and candidates:
        texts: list[str] = []
        for part in candidates[0].get("content", {}).get("parts", []):
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
        if texts:
            return "\n".join(texts).strip()

    return ""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def redact_for_preview(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: redact_for_preview(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_for_preview(item) for item in value]
    if isinstance(value, str):
        if value.startswith("data:") and ";base64," in value:
            prefix, _, encoded = value.partition(",")
            return f"{prefix},<base64 omitted len={len(encoded)}>"
        if len(value) > 500:
            return f"{value[:200]}...<truncated len={len(value)}>"
    return value


def prepare_samples(
    *,
    input_jsonl_path: Path,
    id_fields: list[str],
    start_index: int,
    limit: Optional[int],
    completed_source_lines: set[int],
) -> list[Sample]:
    samples: list[Sample] = []
    for row_index, (source_line, record) in enumerate(iter_jsonl(input_jsonl_path)):
        if row_index < start_index:
            continue
        if source_line in completed_source_lines:
            continue
        sample_id = detect_sample_id(record, row_index=row_index, source_line=source_line, id_fields=id_fields)
        samples.append(
            Sample(
                row_index=row_index,
                source_line=source_line,
                sample_id=sample_id,
                record=record,
            )
        )
        if limit is not None and len(samples) >= limit:
            break
    return samples


def process_one_sample(
    *,
    sample: Sample,
    args: argparse.Namespace,
    input_jsonl_path: Path,
    image_root: Optional[Path],
    endpoint: str,
    ak: str,
    prompt_template: str,
    system_prompt: str,
    extra_body: dict[str, Any],
    extra_headers: dict[str, str],
) -> tuple[bool, dict[str, Any]]:
    prompt_text = render_prompt(prompt_template, sample=sample)
    image_inputs = detect_images_for_record(
        sample.record,
        image_fields=args.image_field,
        source_jsonl_path=input_jsonl_path,
        image_root=image_root,
    )

    started_at = now_iso()
    start_time = time.time()
    last_error: Exception | None = None

    for candidate_endpoint in choose_endpoint_candidates(endpoint):
        for attempt in range(args.retries + 1):
            try:
                payload, image_refs, compression_profile, payload_chars = build_payload_under_budget(
                    api=args.api,
                    model=args.model,
                    user_prompt=prompt_text,
                    system_prompt=system_prompt,
                    images=image_inputs,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    image_detail=args.image_detail,
                    max_request_chars=args.max_request_chars,
                    max_image_ref_chars=args.max_image_ref_chars,
                    disable_auto_compress=args.disable_auto_compress,
                )
                payload = deep_merge(payload, extra_body)
                response_json = post_json(
                    endpoint=candidate_endpoint,
                    ak=ak,
                    payload=payload,
                    timeout_seconds=args.timeout_seconds,
                    extra_headers=extra_headers,
                )
                response_text = extract_output_text(response_json)
                result: dict[str, Any] = {
                    "source_line": sample.source_line,
                    "row_index": sample.row_index,
                    "sample_id": sample.sample_id,
                    "api": args.api,
                    "endpoint": candidate_endpoint,
                    "model": args.model,
                    "requested_at": started_at,
                    "duration_seconds": round(time.time() - start_time, 3),
                    "image_inputs": [image.resolved for image in image_inputs],
                    "image_ref_lengths": [len(ref) for ref in image_refs],
                    "compression_profile": compression_profile,
                    "payload_chars": payload_chars,
                    "response_text": response_text,
                    "record": sample.record,
                }
                if args.save_prompt:
                    result["prompt_text"] = prompt_text
                if args.save_raw_response:
                    result["raw_response"] = response_json
                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)
                return True, result
            except Exception as exc:
                last_error = exc
                if attempt < args.retries:
                    time.sleep(args.retry_backoff * (attempt + 1))
                else:
                    break

    error_record: dict[str, Any] = {
        "source_line": sample.source_line,
        "row_index": sample.row_index,
        "sample_id": sample.sample_id,
        "api": args.api,
        "endpoint": endpoint,
        "model": args.model,
        "requested_at": started_at,
        "duration_seconds": round(time.time() - start_time, 3),
        "error": str(last_error) if last_error else "Unknown error",
        "record": sample.record,
    }
    if args.save_prompt:
        error_record["prompt_text"] = prompt_text
    error_record["image_inputs"] = [image.resolved for image in image_inputs]
    if args.sleep_seconds > 0:
        time.sleep(args.sleep_seconds)
    return False, error_record


def print_dry_run(
    *,
    sample: Sample,
    args: argparse.Namespace,
    input_jsonl_path: Path,
    image_root: Optional[Path],
    endpoint: str,
    prompt_template: str,
    system_prompt: str,
    extra_body: dict[str, Any],
) -> None:
    prompt_text = render_prompt(prompt_template, sample=sample)
    image_inputs = detect_images_for_record(
        sample.record,
        image_fields=args.image_field,
        source_jsonl_path=input_jsonl_path,
        image_root=image_root,
    )
    payload, image_refs, compression_profile, payload_chars = build_payload_under_budget(
        api=args.api,
        model=args.model,
        user_prompt=prompt_text,
        system_prompt=system_prompt,
        images=image_inputs,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        image_detail=args.image_detail,
        max_request_chars=args.max_request_chars,
        max_image_ref_chars=args.max_image_ref_chars,
        disable_auto_compress=args.disable_auto_compress,
    )
    payload = deep_merge(payload, extra_body)
    summary = {
        "sample_id": sample.sample_id,
        "source_line": sample.source_line,
        "endpoint": endpoint,
        "image_inputs": [image.resolved for image in image_inputs],
        "image_ref_lengths": [len(ref) for ref in image_refs],
        "compression_profile": compression_profile,
        "payload_chars": payload_chars,
        "payload_preview": redact_for_preview(payload),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")
    if args.start_index < 0:
        raise SystemExit("--start-index must be >= 0")
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be >= 0")

    input_jsonl_path = Path(args.input_jsonl).expanduser().resolve()
    if not input_jsonl_path.is_file():
        raise SystemExit(f"Input JSONL not found: {input_jsonl_path}")

    output_jsonl_path = Path(args.output_jsonl).expanduser().resolve()
    error_jsonl_path = make_error_path(output_jsonl_path)
    image_root = Path(args.image_root).expanduser().resolve() if args.image_root else None
    endpoint = choose_endpoint(api=args.api, model=args.model, endpoint_override=args.endpoint)
    prompt_template = read_text_arg(args.prompt, args.prompt_file, name="prompt", required=True)
    system_prompt = read_text_arg(args.system_prompt, args.system_prompt_file, name="system-prompt", required=False)
    extra_body = read_extra_body(args)
    extra_headers = parse_headers(args.header)
    ak = read_ak(args)

    completed_source_lines = set()
    if not args.no_resume:
        completed_source_lines = load_completed_source_lines(output_jsonl_path)
        if completed_source_lines:
            print(f"[info] resume mode: skip {len(completed_source_lines)} completed rows")

    samples = prepare_samples(
        input_jsonl_path=input_jsonl_path,
        id_fields=args.id_field,
        start_index=args.start_index,
        limit=args.limit,
        completed_source_lines=completed_source_lines,
    )
    print(
        f"[info] input={input_jsonl_path} selected={len(samples)} api={args.api} model={args.model} endpoint={endpoint}"
    )
    if not samples:
        print("[info] no rows to process")
        return

    if args.dry_run:
        print_dry_run(
            sample=samples[0],
            args=args,
            input_jsonl_path=input_jsonl_path,
            image_root=image_root,
            endpoint=endpoint,
            prompt_template=prompt_template,
            system_prompt=system_prompt,
            extra_body=extra_body,
        )
        return

    output_lock = threading.Lock()
    error_lock = threading.Lock()
    output_flush_counter = [0]
    error_flush_counter = [0]

    processed = 0
    success_count = 0
    error_count = 0

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(
                process_one_sample,
                sample=sample,
                args=args,
                input_jsonl_path=input_jsonl_path,
                image_root=image_root,
                endpoint=endpoint,
                ak=ak,
                prompt_template=prompt_template,
                system_prompt=system_prompt,
                extra_body=extra_body,
                extra_headers=extra_headers,
            )
            for sample in samples
        ]

        for future in as_completed(futures):
            ok, payload = future.result()
            processed += 1
            if ok:
                success_count += 1
                append_jsonl(
                    output_jsonl_path,
                    payload,
                    output_lock,
                    args.flush_every,
                    output_flush_counter,
                )
            else:
                error_count += 1
                append_jsonl(
                    error_jsonl_path,
                    payload,
                    error_lock,
                    args.flush_every,
                    error_flush_counter,
                )

            if args.progress_every > 0 and (processed % args.progress_every == 0 or processed == len(samples)):
                print(
                    f"[progress] processed={processed}/{len(samples)} success={success_count} error={error_count}"
                )

    print(
        f"[done] output={output_jsonl_path} errors={error_jsonl_path} success={success_count} error={error_count}"
    )


if __name__ == "__main__":
    main()
