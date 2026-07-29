#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str((Path(__file__).parent.parent / "utils")))

from typing import Any, Dict, Tuple


import requests

from openai_cost_utils import is_openai_reasoning_model, normalize_reasoning_effort
from openai_responses_compat import responses_endpoint_from_base_url
from direct_utils import (
    add_common_args,
    build_user_content,
    load_samples,
    print_dry_run_summary,
    resolve_output_paths,
    run_direct_batch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct TWMI-Bench inference with OpenAI Responses API.")
    add_common_args(parser)
    parser.add_argument("--model", type=str, default="gpt-5.4-0305-global")
    parser.add_argument("--api_key", type=str, default="", help="API key. Prefer OPENAI_API_KEY or --api_config.")
    parser.add_argument("--base_url", type=str, default="", help="OpenAI-compatible base URL.")
    parser.add_argument("--api_config", type=str, default="", help="Path to JSON file with api_key/base_url.")
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--retry_delay", type=float, default=5.0)
    parser.add_argument("--timeout_seconds", type=float, default=300.0)
    parser.add_argument(
        "--reasoning_effort",
        choices=("none", "low", "medium", "high", "xhigh", "api-default"),
        default="high",
        help="Reasoning effort for OpenAI-compatible reasoning models.",
    )
    return parser.parse_args()


def read_api_config(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def extract_response_text(body: Dict[str, Any]) -> str:
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            if content.strip():
                return content.strip()
        if isinstance(content, list):
            texts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            joined = "\n".join(texts).strip()
            if joined:
                return joined
        for key in ("reasoning_content", "reasoning", "reasoning_text"):
            value = message.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        annotations = message.get("annotations")
        if isinstance(annotations, list):
            texts = [
                item.get("text", "")
                for item in annotations
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            ]
            if texts:
                return "\n".join(texts).strip()
    output = body.get("output")
    if isinstance(output, list):
        texts = []
        for item in output:
            if not isinstance(item, dict):
                continue
            for part in item.get("content", []) or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        if texts:
            return "\n".join(texts).strip()
    return ""


def extract_usage(body: Dict[str, Any]) -> Dict[str, int]:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": int(usage.get("total_tokens") or prompt_tokens + completion_tokens),
    }


def default_model_key(model: str, reasoning_effort: str) -> str:
    model_key = model.replace("/", "_").replace(":", "_")
    if (
        model_key.lower().startswith("gpt-5")
        and is_openai_reasoning_model(model)
        and normalize_reasoning_effort(reasoning_effort) is not None
    ):
        if model_key == "gpt-5.4":
            return "gpt-5.4-thinking"
        return f"{model_key}-thinking"
    return model_key


def main() -> None:
    args = parse_args()
    samples = load_samples(args)
    model_key = default_model_key(args.model, args.reasoning_effort)
    out_dir, output_jsonl, summary_json = resolve_output_paths(args, model_key)
    if not samples:
        print("[info] no samples selected")
        return
    if args.dry_run:
        print_dry_run_summary(samples[0], model=args.model, driver="openai_responses_direct")
        return

    config = read_api_config(args.api_config)
    api_key = args.api_key or config.get("api_key") or os.environ.get("OPENAI_API_KEY") or ""
    base_url = args.base_url or config.get("base_url") or os.environ.get("OPENAI_BASE_URL") or ""
    endpoint = responses_endpoint_from_base_url(base_url)
    if not api_key:
        raise RuntimeError("Missing API key. Provide --api_key, --api_config, or OPENAI_API_KEY.")

    def should_retry(exc: BaseException) -> bool:
        text = str(exc).lower()
        name = type(exc).__name__.lower()
        retry_markers = [
            "429",
            "ratelimit",
            "rate limit",
            "timeout",
            "timed out",
            "connection error",
            "connection aborted",
            "connection reset",
            "apiconnectionerror",
            "remoteprotocolerror",
            "remotedisconnected",
            "remote end closed",
            "server disconnected",
            "temporarily unavailable",
            "503",
            "502",
            "504",
        ]
        return any(marker in text or marker in name for marker in retry_markers)

    def request_one(sample) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        response_content: list[Dict[str, Any]] = []
        for part in build_user_content(
            sample,
            max_image_pixels=args.max_image_pixels,
            image_quality=args.image_quality,
            image_max_size_mb=args.image_max_size_mb,
        ):
            if part.get("type") == "text":
                response_content.append({"type": "input_text", "text": str(part.get("text") or "")})
            elif part.get("type") == "image_url":
                image_url = part.get("image_url")
                if isinstance(image_url, dict):
                    image_url = image_url.get("url")
                response_content.append({"type": "input_image", "image_url": str(image_url or "")})
        response_input = [{"role": "user", "content": response_content}]
        last_error: BaseException | None = None
        for attempt in range(args.max_retries):
            try:
                request_temperature = 1.0 if args.model.lower() == "kimi-k2.5" else args.temperature
                payload = {
                    "model": args.model,
                    "input": response_input,
                    "max_output_tokens": args.max_completion_tokens,
                    "stream": False,
                }
                request_reasoning_effort = None
                if is_openai_reasoning_model(args.model):
                    request_reasoning_effort = normalize_reasoning_effort(args.reasoning_effort)
                    if request_reasoning_effort is not None:
                        payload["reasoning"] = {"effort": request_reasoning_effort}
                else:
                    payload["temperature"] = request_temperature
                response = requests.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=args.timeout_seconds,
                )
                response_text = response.text
                try:
                    body = response.json()
                except Exception as exc:
                    raise RuntimeError(
                        f"non-json response status={response.status_code} body={response_text[:800]}"
                    ) from exc
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"request failed status={response.status_code} body={json.dumps(body, ensure_ascii=False)[:800]}"
                    )
                return (
                    extract_response_text(body),
                    extract_usage(body),
                    {
                        "messages": "openai_responses_multimodal",
                        "attempt": attempt + 1,
                        "endpoint": endpoint,
                        "temperature": request_temperature,
                        "reasoning_effort": request_reasoning_effort,
                        "raw_response_preview": json.dumps(body, ensure_ascii=False)[:2000],
                    },
                )
            except Exception as exc:
                last_error = exc
                if attempt < args.max_retries - 1 and should_retry(exc):
                    wait_time = args.retry_delay * (2 ** attempt)
                    print(f"[RETRY] {sample.sample_id}: {type(exc).__name__}: {exc}; retry in {wait_time}s")
                    time.sleep(wait_time)
                    continue
                raise
        raise RuntimeError(f"request failed: {last_error}")

    run_direct_batch(
        samples=samples,
        args=args,
        out_dir=out_dir,
        output_jsonl=output_jsonl,
        summary_json=summary_json,
        model=args.model,
        driver="openai_responses_direct",
        request_one=request_one,
    )


if __name__ == "__main__":
    main()
