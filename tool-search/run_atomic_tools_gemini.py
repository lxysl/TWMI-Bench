#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str((Path(__file__).parent.parent / "utils")))

from typing import Any, Dict, List, Optional, Tuple

# Add parent directory to Python path

from PIL import Image

from atomic_tool_registry import (
    AtomicState,
    execute_tool_call,
    get_image_tool_names,
    sanitize_anyof_for_moonshot,
)
from atomic_toolbox_multi import MultiToolInputError
from atomic_toolbox_tool_search import (
    TOOL_SEARCH_NAME,
    build_default_atomic_tools_schema,
    get_default_tool_names,
    get_tool_schema_by_name,
    search_atomic_tools,
)
from common_utils import ensure_dir, read_json, write_json, image_to_data_url, utc_ts, get_native_image_params
from dataset_utils import resolve_dataset_root, resolve_image_path
from gemini_native_compat import DEFAULT_GEMINI_AK_FILE, DEFAULT_GEMINI_BASE_URL, make_gemini_client
from openai_cost_utils import (
    NewAPICostTracker,
    add_usage,
    build_chat_completion_kwargs,
    summarize_cost,
)

IMAGE_TOOLS = set(get_image_tool_names())
DEFAULT_TOOL_NAMES = get_default_tool_names()
DEFAULT_TOOL_NAME_SET = set(DEFAULT_TOOL_NAMES)

SYSTEM_PROMPT_TEMPLATE = """You are a multimodal reasoning agent that solves visual questions step by step.

You have access to:
1. **Default callable tools**: tool_search, get_image_size, crop, zoom_in, resize, rotate, flip, autocontrast, sharpen, multi_concat, multi_absdiff
   (You may still call tool_search to look up usage of any default tool, but their schemas are already loaded, so additional searching is usually unnecessary unless you are unsure how to use them.)
2. **Specialized image tools**: not loaded initially. Call tool_search with a short query such as "edge detection", "compare two images", "count objects", "threshold text", or "align images" to discover the relevant tools. Only tools returned by tool_search become callable in later turns.

There is no generic `count` tool or `count` namespace. If you need counting, search for tools related to connected components, contours, Hough circles/lines, or grid-based localization instead.

## Image Management

- Original input images use the indices shown in the user message.
- Image 1 - {last_original_image_index} = original input image
- Image {first_generated_image_index}, {second_generated_image_index}, {third_generated_image_index} ... = processed images (created by tools)
- Each tool creates a NEW image with the next available index.
- Generated images are saved as transformed_image_<image_index>.png
- After each operation, you'll see the new image and its index

## Workflow (ReAct Pattern)

For each step:
1. **Think**: What do I need to do?
2. **Act**: Use tools
3. **Observe**: Look at the results
4. **Repeat** until you have the answer
5. **Answer**: Give your final answer

## Critical Rules (IMPORTANT!)

1. **Do NOT mix action and answer**:
   - If you use tool, do NOT include <answer> in the same response
   - Wait for results first, then answer
   - <answer> only appears when you're completely done

2. **After tools, you'll see**:
   - The image results of your operations and new image index
   - Review these before continuing

3. **Image indexing is simple**:
   - Original input images occupy the first several indices shown in the user message
   - Tool-generated images use the later indices in creation order
   - Use the right image_index for each tool

4. **Crop / zoom_in coordinates (absolute pixels)**:
   - param MUST be {{"x1": ..., "y1": ..., "x2": ..., "y2": ...}}.
   - These are absolute pixel coordinates in the source image's pixel grid.
     (x1, y1) is the inclusive top-left corner; (x2, y2) is the exclusive bottom-right corner.
   - Constraints: 0 <= x1 < x2 <= image_width, 0 <= y1 < y2 <= image_height.
   - If the image dimensions are unknown, call get_image_size first.

5. **ALWAYS use tools, NEVER guess**:
   - Use image tools to examine the image carefully
   - Use tool_search before specialized operations such as edge detection, thresholding, contours, counting, color masks, template matching, alignment, optical flow, or stitching
   - Do NOT make up information!

6. **No fake count tool**:
   - There is no generic `count` tool or `count` namespace.
   - If you need counting, search for tools related to `connected_components`, `contours`, `hough_circles`, `hough_lines`, `draw_grid`, or `watershed`.

## Tips for Success

✅ **DO**:
- Think step by step
- Use simple, clear tool calls
- Wait for results before answering
- Use image_index correctly

❌ **DON'T**:
- Don't put <answer> with tool use in same response
- Don't guess facts - inspect the images with tools
- Don't use wrong image_index
- Don't call specialized tools until tool_search has returned them
- Don't forget to specify required arguments"""

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_ANSWER_UNCLOSED_RE = re.compile(r"<answer>(.*)", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_TOOL_LOG_RE = re.compile(r"<tool_log>.*?</tool_log>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_TAG_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_TAG_RE = re.compile(r"</think>", re.IGNORECASE)
_LOCAL_XML_TAG_RE = re.compile(r"</?(?:answer|tool_log|think|body|html)>", re.IGNORECASE)
_OPTION_ANSWER_RE = re.compile(
    r"(?:final\s+answer|correct\s+answer|answer|option)\s*(?:is|:)?\s*([A-H])\b",
    re.IGNORECASE,
)
_STANDALONE_OPTION_RE = re.compile(r"^\s*([A-H])\s*(?:[.)、:：])?\s*$", re.IGNORECASE)
_DIRECT_ANSWER_CUE_RE = re.compile(
    r"\b(?:final\s+answer|answer\s*(?:is|:)|option\s+[A-H]\b|yes\b|no\b|true\b|false\b)\b",
    re.IGNORECASE,
)
_DIRECT_ACTION_CUE_RE = re.compile(
    r"\b(?:use|using|inspect|inspection|analy[sz]e|crop|zoom|resize|rotate|flip|search|tool(?:_search)?|need\s+to|let\s+me|first|next|then|observe|call)\b",
    re.IGNORECASE,
)


def _is_retryable_api_error(e: Exception) -> bool:
    error_str = str(e)
    type_name = str(type(e).__name__)
    hard_failure_tokens = (
        "无可用渠道",
        "无可用模型",
        "no available channel",
        "no channel available",
        "model not available",
    )
    if any(token in error_str.lower() for token in hard_failure_tokens):
        return False
    status = getattr(e, "status_code", None) or getattr(e, "status", None)
    if status in {429, 502, 503, 504}:
        return True
    retry_tokens = (
        "429",
        "502",
        "503",
        "504",
        "RateLimitError",
        "Timeout",
        "timeout",
        "APIConnectionError",
        "connection",
        "Connection",
        "temporarily unavailable",
    )
    return any(token in error_str or token in type_name for token in retry_tokens)


def normalize_model_output_text(text: str) -> Tuple[str, List[str], Dict[str, Any]]:
    normalized = text or ""
    warnings: List[str] = []
    flags: Dict[str, Any] = {}

    open_tags = list(_THINK_OPEN_TAG_RE.finditer(normalized))
    close_tags = list(_THINK_CLOSE_TAG_RE.finditer(normalized))
    if len(open_tags) > len(close_tags):
        missing = len(open_tags) - len(close_tags)
        normalized = normalized + ("</think>" * missing)
        flags["had_unclosed_think"] = True
        warnings.append(
            f"Found unclosed <think> tag, auto-closed {missing} tag(s) and will continue the same session"
        )

    return normalized, warnings, flags


def _clean_answer_text(text: str) -> str:
    cleaned = _THINK_RE.sub(" ", text or "")
    cleaned = _TOOL_LOG_RE.sub(" ", cleaned)
    cleaned = _LOCAL_XML_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    option_match = _OPTION_ANSWER_RE.search(cleaned)
    if option_match:
        return option_match.group(1).upper()

    standalone = _STANDALONE_OPTION_RE.match(cleaned)
    if standalone:
        return standalone.group(1).upper()

    return cleaned


def _extract_answer_text(text: str) -> str:
    """Extract final answer text with XML-tag preference and safe fallbacks."""
    raw = text or ""
    m = _ANSWER_RE.search(raw)
    if m:
        return _clean_answer_text(m.group(1))

    m2 = _ANSWER_UNCLOSED_RE.search(raw)
    if m2:
        return _clean_answer_text(m2.group(1))

    return _clean_answer_text(raw)


def _has_direct_answer_attempt(text: str) -> bool:
    raw = text or ""
    if _ANSWER_RE.search(raw) or _ANSWER_UNCLOSED_RE.search(raw):
        return True

    cleaned = _clean_answer_text(raw)
    if not cleaned:
        return False
    if _OPTION_ANSWER_RE.search(cleaned) or _STANDALONE_OPTION_RE.match(cleaned):
        return True
    if _DIRECT_ANSWER_CUE_RE.search(cleaned):
        return True
    if _DIRECT_ACTION_CUE_RE.search(cleaned):
        return False
    return True


def build_system_prompt(original_image_count: int) -> str:
    # Indices shown to the model are 1-based.
    last_original_image_index = original_image_count
    first_generated_image_index = original_image_count + 1
    second_generated_image_index = original_image_count + 2
    third_generated_image_index = original_image_count + 3

    return (
        SYSTEM_PROMPT_TEMPLATE.format(
            last_original_image_index=last_original_image_index,
            first_generated_image_index=first_generated_image_index,
            second_generated_image_index=second_generated_image_index,
            third_generated_image_index=third_generated_image_index
        )
    )


def _build_active_tools_schema(active_tool_names: set[str]) -> List[Dict[str, Any]]:
    ordered_names = list(DEFAULT_TOOL_NAMES)
    ordered_names.extend(sorted(name for name in active_tool_names if name not in DEFAULT_TOOL_NAME_SET))

    tools: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for name in ordered_names:
        if name in seen:
            continue
        schema = get_tool_schema_by_name(name)
        if schema is not None:
            tools.append(schema)
            seen.add(name)
    return tools


def _activate_search_results(
    search_result: Dict[str, Any],
    active_tool_names: set[str],
    discovered_tools: Dict[str, Dict[str, Any]],
) -> None:
    for item in search_result.get("results", []):
        if not isinstance(item, dict):
            continue
        tool_name = str(item.get("tool_name", "")).strip()
        if not tool_name or tool_name == TOOL_SEARCH_NAME or tool_name not in IMAGE_TOOLS:
            continue
        active_tool_names.add(tool_name)
        discovered_tools[tool_name] = item


def _summarize_search_results(query: str, search_out: Dict[str, Any]) -> str:
    results = search_out.get("results") or []
    activated = [
        item for item in results
        if isinstance(item, dict)
        and str(item.get("tool_name", "")).strip()
        and str(item.get("tool_name", "")).strip() != TOOL_SEARCH_NAME
        and str(item.get("tool_name", "")).strip() in IMAGE_TOOLS
    ]
    if not activated:
        return (
            f"tool_search returned 0 tools for query={query!r}. "
            "Try different keywords (e.g. 'edge detection', 'connected components', "
            "'optical flow', 'template match')."
        )
    lines = [
        f"tool_search returned {len(activated)} tool(s) and added them to your callable tools:"
    ]
    for item in activated:
        tool_name = str(item.get("tool_name", "")).strip()
        description = str(item.get("description", "")).strip()
        lines.append(f"- {tool_name}: {description}")
    lines.append(
        "Full parameter schemas are now visible in the tools list for the next turn."
    )
    return "\n".join(lines)


def run_one(
    client: Any,
    task_json: Path,
    dataset_root: Path,
    images_dir: Optional[Path],
    out_dir: Path,
    model: str,
    temperature: float,
    max_rounds: int,
    max_tool_calls: int,
    max_image_pixels: int = 2048 * 2048,
    image_quality: int = 95,
    image_max_size_mb: float = 3.5,
) -> Dict[str, Any]:
    """Run atomic tools mode for one task with multi-turn conversation."""
    
    task_cfg = read_json(task_json)
    img_path_result = resolve_image_path(task_json, task_cfg, dataset_root, images_dir)
    
    # Handle single or multiple images
    if isinstance(img_path_result, list):
        img_paths = img_path_result
    else:
        img_paths = [img_path_result]

    run_dir = ensure_dir(out_dir / task_json.stem)
    tool_images_dir = ensure_dir(run_dir / "tool_images")

    # Copy original image(s)
    orig_copies: List[Path] = []
    for i, img_path in enumerate(img_paths):
        if len(img_paths) == 1:
            orig_copy = run_dir / "orig.png"
        else:
            orig_copy = run_dir / f"orig_{i}.png"
        Image.open(img_path).save(orig_copy, "PNG")
        orig_copies.append(orig_copy)
    
    orig_copy = orig_copies[0]

    state = AtomicState(orig_paths=orig_copies, processed_dir=tool_images_dir)

    active_tool_names = set(DEFAULT_TOOL_NAMES)
    discovered_tools: Dict[str, Dict[str, Any]] = {}
    _needs_moonshot_compat = "kimi" in model.lower()
    tools = _build_active_tools_schema(active_tool_names)
    if _needs_moonshot_compat:
        tools = sanitize_anyof_for_moonshot(tools)

    prompt = (task_cfg.get("input") or {}).get("prompt", "")

    # Build initial user message with all input images
    # Use max_size_mb to ensure original images don't exceed API limits
    user_content: List[Dict[str, Any]] = []
    for i, oc in enumerate(orig_copies):
        user_content.append({"type": "image_url", "image_url": {"url": image_to_data_url(oc, max_image_pixels, image_quality, max_size_mb=image_max_size_mb)}})
    
    if len(orig_copies) == 1:
        user_content.append({"type": "text", "text": f"[Image 1: original input]\n\n{prompt}"})
        history_text = f"[Image 1: original input - {img_paths[0].name}]\n\n{prompt}"
    else:
        img_labels = ", ".join([f"Image {i + 1}" for i in range(len(orig_copies))])
        user_content.append({"type": "text", "text": f"[{img_labels}: original inputs]\n\n{prompt}"})
        history_text = f"[{img_labels}: original inputs - {', '.join([p.name for p in img_paths])}]\n\n{prompt}"

    # Initialize messages with image index info
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(len(orig_copies))},
        {"role": "user", "content": user_content},
    ]

    # Track conversation history for JSON export (without base64)
    conversation_history: List[Dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(len(orig_copies))},
        {"role": "user", "content": history_text},
    ]

    tool_use_list: List[Dict[str, Any]] = []
    usage = {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    cost_tracker = NewAPICostTracker.from_env(model=model)
    api_request_costs: List[Dict[str, Any]] = []
    tool_calls_total = 0
    final_answer = ""
    all_warnings: List[str] = []
    behavior_flags: Dict[str, Any] = {
        "answered_before_first_tool": False,
        "had_unclosed_think": False,
    }
    tool_budget_exhausted = False  # Disable tools once call budget is consumed
    force_final_answer_mode = False  # When true, disable tools and force answer generation

    def _request_final_answer(reason: str, disable_tools: bool = False) -> None:
        nonlocal force_final_answer_mode
        if disable_tools:
            force_final_answer_mode = True
        prompt_text = (
            f"{reason} Please provide your final answer now with NO additional tool calls. "
            f"Use EXACT format: <answer>YOUR_FINAL_ANSWER</answer>."
        )
        messages.append({"role": "user", "content": prompt_text})
        conversation_history.append({"role": "user", "content": f"[System request] {prompt_text}"})

    def _chat_completion(label: str, **api_kwargs: Any) -> Any:
        started_at = time.time()
        resp = client.chat.completions.create(**api_kwargs)
        ended_at = time.time()
        usage["api_calls"] += 1
        add_usage(usage, resp)
        api_request_costs.append(
            cost_tracker.record_chat_completion(
                resp=resp,
                started_at=started_at,
                ended_at=ended_at,
                label=label,
            )
        )
        return resp

    for turn in range(max_rounds):
        tools = _build_active_tools_schema(active_tool_names)
        if _needs_moonshot_compat:
            tools = sanitize_anyof_for_moonshot(tools)
        api_kwargs = build_chat_completion_kwargs(
            model=model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=4000,
        )
        if not tool_budget_exhausted and not force_final_answer_mode:
            api_kwargs["tools"] = tools
            api_kwargs["tool_choice"] = "auto"

        resp = _chat_completion(f"turn_{turn}", **api_kwargs)

        msg = resp.choices[0].message
        raw_content = msg.content or ""
        raw_content, normalize_warnings, normalize_flags = normalize_model_output_text(raw_content)
        all_warnings.extend([f"[turn {turn}] {w}" for w in normalize_warnings])
        if normalize_flags.get("had_unclosed_think"):
            behavior_flags["had_unclosed_think"] = True
        tool_calls_from_api = getattr(msg, "tool_calls", None) or []

        # Save raw output
        raw_parts = [raw_content] if raw_content else []
        if tool_calls_from_api:
            raw_parts.append("\n--- Function Calls ---")
            for tc in tool_calls_from_api:
                raw_parts.append(f"Tool: {tc.function.name}")
                raw_parts.append(f"Arguments: {tc.function.arguments}")
        (run_dir / f"raw_model_output_turn_{turn}.txt").write_text("\n".join(raw_parts), encoding="utf-8")

        # Process tool calls
        if tool_calls_from_api:
            assistant_message = msg.model_dump()
            assistant_message["content"] = raw_content
            messages.append(assistant_message)
            if raw_content:
                conversation_history.append({"role": "assistant", "content": raw_content})

            image_messages: List[Dict[str, Any]] = []
            image_history: List[Dict[str, Any]] = []
            for tc in tool_calls_from_api:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except Exception as e:
                    args = {}
                    all_warnings.append(f"Failed to parse arguments for tool {name}: {e}")

                # Track tool call
                conversation_history.append({
                    "role": "tool_call",
                    "content": json.dumps({"name": name, "arguments": args}, ensure_ascii=False),
                })

                tool_calls_total += 1
                if tool_calls_total > max_tool_calls:
                    error_out = {
                        "ok": "false",
                        "error": f"Tool-call budget exhausted (max_tool_calls={max_tool_calls}).",
                    }
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    conversation_history.append({
                        "role": "tool_response",
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    all_warnings.append(f"Exceeded max_tool_calls={max_tool_calls}")
                    tool_budget_exhausted = True
                    continue

                if name == TOOL_SEARCH_NAME:
                    search_out = search_atomic_tools(
                        query=args.get("query", ""),
                        max_results=args.get("max_results", 5),
                        category=args.get("category", "any"),
                    )
                    _activate_search_results(search_out, active_tool_names, discovered_tools)
                    tool_use_list.append({
                        "index": len(tool_use_list),
                        "tool_name": TOOL_SEARCH_NAME,
                        "raw_tool_name": name,
                        "arguments": args,
                        "output": search_out,
                        "turn": turn,
                        "timestamp": utc_ts(),
                    })
                    summary = _summarize_search_results(args.get("query", ""), search_out)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": summary,
                    })
                    conversation_history.append({
                        "role": "tool_response",
                        "content": summary,
                    })
                    continue

                # Execute tool
                if name not in IMAGE_TOOLS:
                    error_out = {"ok": "false", "error": f"Unknown atomic image tool: {name}"}
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    conversation_history.append({
                        "role": "tool_response",
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    all_warnings.append(f"Unknown tool {name}")
                    continue

                if name not in active_tool_names:
                    error_out = {
                        "ok": "false",
                        "error": f"Atomic image tool '{name}' is not active. Call tool_search first and use a returned tool.",
                    }
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    conversation_history.append({
                        "role": "tool_response",
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    all_warnings.append(f"Inactive tool {name}")
                    continue

                try:
                    out = execute_tool_call(state, name, args)

                    tool_use_list.append({
                        "index": len(tool_use_list),
                        "tool_name": name,
                        "raw_tool_name": name,
                        "arguments": args,
                        "output": out,
                        "turn": turn,
                        "timestamp": utc_ts(),
                    })

                    # Tool responses must be consecutive after an assistant
                    # message with tool_calls. Images are sent after all tool
                    # responses for this turn have been appended.
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(out, ensure_ascii=False),
                    })
                    conversation_history.append({
                        "role": "tool_response",
                        "content": json.dumps(out, ensure_ascii=False),
                    })

                    out_path_str = out.get("output_path")
                    if out_path_str:
                        new_index = out["new_image_index"]
                        out_path = Path(out_path_str)
                        label = out.get("label", "")
                        img_info = f"[Image {new_index}: {name}"
                        if label:
                            img_info += f" - {label}"
                        img_info += "]"

                        img_count = (
                            sum(
                                1
                                for m in messages
                                if isinstance(m.get("content"), list)
                                and any(c.get("type") == "image_url" for c in m["content"] if isinstance(c, dict))
                            )
                            + len(image_messages)
                        )
                        image_params = get_native_image_params(img_count)
                        # 统一图像策略：用 CLI 参数覆盖 native 默认值，确保各类模型收到一致图像
                        image_params["max_pixels"] = max_image_pixels
                        image_params["quality"] = image_quality
                        image_params["max_size_mb"] = image_max_size_mb

                        image_messages.append({
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": image_to_data_url(
                                    out_path,
                                    max_pixels=image_params["max_pixels"],
                                    quality=image_params["quality"],
                                    max_size_mb=image_params["max_size_mb"]
                                )}},
                                {"type": "text", "text": img_info},
                            ],
                        })
                        image_history.append({
                            "role": "user",
                            "content": f"{img_info} - {out_path.name}",
                        })

                except Exception as e:
                    error_out = {"ok": "false", "error": str(e)}
                    if isinstance(e, MultiToolInputError):
                        error_out["image_sizes"] = e.image_sizes
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    conversation_history.append({
                        "role": "tool_response",
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    all_warnings.append(f"Tool {name} error: {e}")

            messages.extend(image_messages)
            conversation_history.extend(image_history)

            if tool_budget_exhausted:
                if turn < max_rounds - 1:
                    _request_final_answer(
                        f"Tool-call budget has been exhausted ({max_tool_calls}).",
                        disable_tools=True,
                    )
                    continue
                break

            # Proactive convergence: after the penultimate reasoning round, force final answer mode.
            if turn >= max_rounds - 2 and turn < max_rounds - 1:
                _request_final_answer(
                    "Only one model round remains.",
                    disable_tools=True,
                )
                continue

            continue  # Next turn

        # No tool calls - this is the final answer
        if turn == 0 and _has_direct_answer_attempt(raw_content):
            behavior_flags["answered_before_first_tool"] = True
            all_warnings.append(
                f"[turn {turn}] Model attempted to answer before using any tools."
            )

        messages.append({"role": "assistant", "content": raw_content})
        conversation_history.append({"role": "assistant", "content": raw_content})

        parsed_answer = _extract_answer_text(raw_content)
        if parsed_answer:
            final_answer = parsed_answer
            break

        all_warnings.append(f"[turn {turn}] Empty assistant response with no tools")
        if turn < max_rounds - 1:
            _request_final_answer("Your previous response was empty.", disable_tools=True)
            continue
        break

    # If still no answer (including early breaks), request final answer
    if not final_answer:
        final_prompt = (
            "Please provide your final answer now based on all the information gathered. "
            "Use EXACT format: <answer>YOUR_FINAL_ANSWER</answer>."
        )
        messages.append({"role": "user", "content": final_prompt})
        conversation_history.append({"role": "user", "content": final_prompt})

        try:
            final_resp = _chat_completion(
                "final",
                **build_chat_completion_kwargs(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_completion_tokens=4000,
                ),
            )

            final_raw = final_resp.choices[0].message.content or ""
            final_raw, normalize_warnings, normalize_flags = normalize_model_output_text(final_raw)
            all_warnings.extend([f"[final] {w}" for w in normalize_warnings])
            if normalize_flags.get("had_unclosed_think"):
                behavior_flags["had_unclosed_think"] = True
            (run_dir / "raw_model_output_final.txt").write_text(final_raw, encoding="utf-8")
            conversation_history.append({"role": "assistant", "content": final_raw})
            final_answer = _extract_answer_text(final_raw)
        except Exception as e:
            all_warnings.append(f"Failed to get final answer: {e}")

    # Save outputs
    (run_dir / "model_answer.txt").write_text(final_answer, encoding="utf-8")
    write_json(run_dir / "tool_use_list.json", tool_use_list)

    # Save image index tracking
    image_list = state.get_image_list()
    write_json(run_dir / "image_index.json", image_list)

    # Save conversation history as formatted JSON
    tools_schema = _build_active_tools_schema(active_tool_names)
    tools_json = json.dumps(tools_schema, ensure_ascii=False)
    conversation_record = {
        "task_id": task_cfg.get("task_id", ""),
        "tools": tools_json,
        "default_tools": DEFAULT_TOOL_NAMES,
        "default_tools_schema": build_default_atomic_tools_schema(),
        "discovered_tools": discovered_tools,
        "images": image_list,
        "messages": conversation_history,
        "final_answer": final_answer,
    }
    with open(run_dir / "conversation.json", "w", encoding="utf-8") as f:
        json.dump(conversation_record, f, ensure_ascii=False, indent=2)

    # Build tool statistics
    image_tool_hist: Dict[str, int] = {}
    tool_search_calls = 0
    for ev in tool_use_list:
        tname = ev.get("tool_name", "")
        if tname in IMAGE_TOOLS:
            image_tool_hist[tname] = image_tool_hist.get(tname, 0) + 1
        elif tname == TOOL_SEARCH_NAME:
            tool_search_calls += 1

    run_meta = {
        "task_id": task_cfg.get("task_id", ""),
        "task_file": str(task_json.resolve()),
        "mode": "atomic",
        "driver": "tools",
        "model": model,
        "temperature": temperature,
        "usage": usage,
        "api_request_costs": api_request_costs,
        "cost_summary": summarize_cost(api_request_costs),
        "effective_tool_calls": len(tool_use_list),
        "total_images": len(state.images),
        "paths": {
            "run_dir": str(run_dir),
            "orig": str(orig_copy),
            "processed_dir": str(tool_images_dir),
        },
        "image_tool_analysis": {
            "image_tool_calls": sum(image_tool_hist.values()),
            "image_tool_hist": image_tool_hist,
        },
        "tool_search_analysis": {
            "tool_search_calls": tool_search_calls,
            "discovered_tool_count": len(discovered_tools),
            "discovered_tool_names": sorted(discovered_tools),
        },
        "behavior_flags": behavior_flags,
        "warnings": all_warnings,
    }
    write_json(run_dir / "run_meta.json", run_meta)
    return run_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_json", type=str, default="")
    ap.add_argument("--task_dir", type=str, default="")
    ap.add_argument("--dataset_root", type=str, default="")
    ap.add_argument("--images_dir", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="", help="Output directory. Default: runs/atomic/{model_name}")
    ap.add_argument("--model", type=str, default="gpt-4o-mini")
    ap.add_argument("--temperature", type=float, default=0.0)
    
    # Multi-turn settings
    ap.add_argument("--max_rounds", type=int, default=30, help="Max model turns")
    ap.add_argument("--max_tool_calls", type=int, default=30, help="Max total tool calls")
    
    # Rate limiting
    ap.add_argument("--task_delay", type=float, default=2.0, help="Delay between tasks (seconds)")
    ap.add_argument("--max_retries", type=int, default=3, help="Max retries for rate limit errors")

    # API config
    ap.add_argument("--api_key", type=str, default="")
    ap.add_argument("--base_url", type=str, default=DEFAULT_GEMINI_BASE_URL)
    ap.add_argument("--api_config", type=str, default="")
    ap.add_argument("--ak_file", type=str, default=DEFAULT_GEMINI_AK_FILE)
    ap.add_argument(
        "--api_format",
        choices=("native", "openai"),
        default="native",
        help="Gemini transport format. Tool-search Gemini currently supports only native generateContent.",
    )

    # Image settings
    ap.add_argument("--max_image_pixels", type=int, default=8192*8192)
    ap.add_argument("--image_quality", type=int, default=95)
    ap.add_argument("--image_max_size_mb", type=float, default=3.5)
    
    # Skip and shard options
    ap.add_argument("--skip_existing", action="store_true", help="Skip tasks that already have run_meta.json")
    ap.add_argument("--shard", type=int, default=0, help="Shard index (0-based) for parallel runs")
    ap.add_argument("--num_shards", type=int, default=1, help="Total number of shards for parallel runs")
    ap.add_argument("--max_tasks", type=int, default=0, help="Max tasks to process (0 = unlimited)")

    args = ap.parse_args()
    if args.api_format != "native":
        raise SystemExit("atomic-with-tool-search/run_atomic_tools_gemini.py supports only --api_format native")

    client = make_gemini_client(
        api_key=args.api_key or None,
        base_url=args.base_url or None,
        api_config=Path(args.api_config) if args.api_config else None,
        ak_file=args.ak_file or None,
    )

    tasks: List[Path] = []
    if args.task_json:
        tasks = [Path(args.task_json)]
    elif args.task_dir:
        tasks = sorted(
            p for p in Path(args.task_dir).glob("*.json")
            if not p.name.startswith("_")
        )
    else:
        raise ValueError("Provide --task_json or --task_dir")

    dataset_root = Path(args.dataset_root) if args.dataset_root else None
    images_dir = Path(args.images_dir) if args.images_dir else None
    
    # Auto-generate out_dir based on mode and model if not specified
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        # Sanitize model name for directory (replace / with _)
        model_name = args.model.replace("/", "_").replace(":", "_")
        out_dir = Path(f"runs/atomic/{model_name}")
    
    # Apply sharding if specified (contiguous blocks, not interleaved)
    if args.num_shards > 1:
        total = len(tasks)
        shard_size = (total + args.num_shards - 1) // args.num_shards  # ceiling division
        start_idx = args.shard * shard_size
        end_idx = min(start_idx + shard_size, total)
        tasks = tasks[start_idx:end_idx]
        print(f"[Shard {args.shard}/{args.num_shards}] Tasks {start_idx}-{end_idx-1} ({len(tasks)} tasks)")

    all_meta = []
    skipped = 0
    processed = 0
    for idx, t in enumerate(tasks):
        # Check max_tasks limit
        if args.max_tasks > 0 and processed >= args.max_tasks:
            print(f"[LIMIT] Reached max_tasks={args.max_tasks}, stopping")
            break
        
        # Skip if already completed (both run_meta.json and model_answer.txt must exist)
        if args.skip_existing:
            run_dir = out_dir / t.stem
            has_meta = (run_dir / "run_meta.json").exists()
            answer_path = run_dir / "model_answer.txt"
            has_answer = answer_path.exists() and bool(answer_path.read_text(encoding="utf-8").strip())
            if has_meta and has_answer:
                skipped += 1
                print(f"[SKIP] {t.name} (already completed)")
                continue
            elif has_meta or has_answer or run_dir.exists():
                # Partial run exists, will be overwritten
                print(f"[RETRY] {t.name} (incomplete run, retrying)")
        
        try:
            ds = resolve_dataset_root(t, dataset_root)
            
            # Retry logic for rate limits
            for attempt in range(args.max_retries):
                try:
                    m = run_one(
                        client=client,
                        task_json=t,
                        dataset_root=ds,
                        images_dir=images_dir,
                        out_dir=out_dir,
                        model=args.model,
                        temperature=args.temperature,
                        max_rounds=args.max_rounds,
                        max_tool_calls=args.max_tool_calls,
                        max_image_pixels=args.max_image_pixels,
                        image_quality=args.image_quality,
                        image_max_size_mb=args.image_max_size_mb,
                    )
                    all_meta.append(m)
                    processed += 1
                    print(f"[OK] {t.name} -> {out_dir / t.stem}")
                    break
                except Exception as e:
                    error_str = str(e)
                    if _is_retryable_api_error(e):
                        if attempt < args.max_retries - 1:
                            wait_time = 5 * (2 ** attempt)
                            print(f"[API RETRY] {t.name}: Waiting {wait_time}s before retry {attempt + 1}/{args.max_retries}...")
                            time.sleep(wait_time)
                        else:
                            print(f"[ERR] {t}: API retry budget exhausted after {args.max_retries} retries")
                            raise
                    else:
                        raise
            
            # Delay between tasks
            if idx < len(tasks) - 1 and args.task_delay > 0:
                time.sleep(args.task_delay)
                
        except Exception as e:
            print(f"[ERR] {t}: {e}")
            traceback.print_exc()

    ensure_dir(out_dir)
    
    # Print summary
    print(f"\n=== Summary ===")
    print(f"Completed: {len(all_meta)}")
    print(f"Skipped: {skipped}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
