#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str((Path(__file__).parent.parent / "utils")))

from typing import Any, Dict, Tuple


from direct_utils import (
    add_common_args,
    build_user_content,
    extract_chat_response_text,
    extract_usage,
    load_samples,
    print_dry_run_summary,
    resolve_output_paths,
    run_direct_batch,
)
from gemini_native_compat import DEFAULT_GEMINI_AK_FILE, DEFAULT_GEMINI_BASE_URL, make_gemini_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct TWMI-Bench inference with native Gemini generateContent.")
    add_common_args(parser)
    parser.add_argument("--model", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--api_key", type=str, default="", help="API key. Prefer --ak_file, GEMINI_API_KEY, or GOOGLE_API_KEY.")
    parser.add_argument("--base_url", type=str, default=DEFAULT_GEMINI_BASE_URL, help="Gemini base URL.")
    parser.add_argument("--api_config", type=str, default="", help="Path to JSON file with api_key/base_url/ak_file.")
    parser.add_argument("--ak_file", type=str, default=DEFAULT_GEMINI_AK_FILE, help="Path to Gemini API key file.")
    parser.add_argument(
        "--api_format",
        choices=("native", "openai"),
        default="native",
        help="Gemini transport format. Direct Gemini currently supports only native generateContent.",
    )
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--retry_delay", type=float, default=5.0)
    parser.add_argument("--timeout_seconds", type=float, default=600.0)
    return parser.parse_args()


def should_retry(exc: BaseException) -> bool:
    text = str(exc).lower()
    name = type(exc).__name__.lower()
    hard_failures = (
        "无可用渠道",
        "无可用模型",
        "no available channel",
        "no channel available",
        "model not available",
    )
    if any(marker in text for marker in hard_failures):
        return False
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status in {429, 502, 503, 504}:
        return True
    retry_markers = (
        "429",
        "ratelimit",
        "rate limit",
        "timeout",
        "timed out",
        "connection error",
        "connection aborted",
        "connection reset",
        "remote end closed",
        "server disconnected",
        "temporarily unavailable",
        "502",
        "503",
        "504",
    )
    return any(marker in text or marker in name for marker in retry_markers)


def main() -> None:
    args = parse_args()
    if args.api_format != "native":
        raise SystemExit("direct/run_direct_gemini.py supports only --api_format native")

    samples = load_samples(args)
    model_key = args.model.replace("/", "_").replace(":", "_")
    out_dir, output_jsonl, summary_json = resolve_output_paths(args, model_key)
    if not samples:
        print("[info] no samples selected")
        return
    if args.dry_run:
        print_dry_run_summary(samples[0], model=args.model, driver="gemini_native_direct")
        return

    client = make_gemini_client(
        api_key=args.api_key or None,
        base_url=args.base_url or None,
        api_config=Path(args.api_config) if args.api_config else None,
        ak_file=args.ak_file or None,
        timeout=args.timeout_seconds,
    )

    def request_one(sample) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        messages = [
            {
                "role": "user",
                "content": build_user_content(
                    sample,
                    max_image_pixels=args.max_image_pixels,
                    image_quality=args.image_quality,
                    image_max_size_mb=args.image_max_size_mb,
                ),
            }
        ]
        last_error: BaseException | None = None
        for attempt in range(args.max_retries):
            try:
                resp = client.chat.completions.create(
                    model=args.model,
                    messages=messages,
                    temperature=args.temperature,
                    max_completion_tokens=args.max_completion_tokens,
                )
                return (
                    extract_chat_response_text(resp),
                    extract_usage(resp),
                    {
                        "messages": "gemini_native_multimodal",
                        "attempt": attempt + 1,
                        "base_url": args.base_url,
                        "temperature": args.temperature,
                        "raw_response_preview": str(resp.model_dump())[:2000],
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
        driver="gemini_native_direct",
        request_one=request_one,
    )


if __name__ == "__main__":
    main()
