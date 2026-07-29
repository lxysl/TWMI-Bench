#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0, str((Path(__file__).parent.parent / "utils")))
from typing import Any, Dict, List, Optional

# Add parent directory to Python path

from common_utils import (
    ensure_dir,
    get_native_image_params,
    image_to_data_url,
    read_json,
    safe_name,
    utc_ts,
    write_json,
)
from dataset_utils import resolve_dataset_root, resolve_image_path
from ast_ops import infer_ops_and_saves, infer_tool_events
from openai_cost_utils import (
    NewAPICostTracker,
    add_usage,
    build_chat_completion_kwargs,
    summarize_cost,
)
from openai_responses_compat import make_openai_responses_client

try:
    from .code_only_utils import (
        exec_python_file,
        list_all_output_images,
        list_transformed_images,
        normalize_model_output_text,
        parse_model_output,
        write_replay_script,
    )
except ImportError:
    from code_only_utils import (
        exec_python_file,
        list_all_output_images,
        list_transformed_images,
        normalize_model_output_text,
        parse_model_output,
        write_replay_script,
    )

_LOCAL_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_LOCAL_CODE_RE = re.compile(r"<code>.*?</code>", re.IGNORECASE | re.DOTALL)
_LOCAL_TOOL_LOG_RE = re.compile(r"<tool_log>.*?</tool_log>", re.IGNORECASE | re.DOTALL)
_LOCAL_XML_TAG_RE = re.compile(r"</?(?:answer|code|tool_log|think|body|html)>", re.IGNORECASE)
_LOCAL_OPTION_ANSWER_RE = re.compile(
    r"(?:final\s+answer|correct\s+answer|answer|option)\s*(?:is|:)?\s*([A-H])\b",
    re.IGNORECASE,
)
_LOCAL_STANDALONE_OPTION_RE = re.compile(r"^\s*([A-H])\s*(?:[.)、:：])?\s*$", re.IGNORECASE)


def _clean_final_answer(text: str) -> str:
    cleaned = _LOCAL_THINK_RE.sub(" ", text or "")
    cleaned = _LOCAL_CODE_RE.sub(" ", cleaned)
    cleaned = _LOCAL_TOOL_LOG_RE.sub(" ", cleaned)
    cleaned = _LOCAL_XML_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    option_match = _LOCAL_OPTION_ANSWER_RE.search(cleaned)
    if option_match:
        return option_match.group(1).upper()

    standalone = _LOCAL_STANDALONE_OPTION_RE.match(cleaned)
    if standalone:
        return standalone.group(1).upper()

    return cleaned


OPENAI_SYSTEM_PROMPT = r'''You are a multimodal reasoning agent. You solve tasks step-by-step using a "Think, Act, Observe" loop.

# IMPORTANT: SERVER ENVIRONMENT NOTICE
You are running in a server environment without a display. This means:
- **DO NOT use `plt.show()`, `cv2.imshow()`, or any display functions** - they will cause errors.
- **DO NOT use `pytesseract` library or `!pip install` commands** - they are not available and will fail.
- **ALWAYS save processed images to files** - this is the ONLY way to preserve them for future turns.
- **Use the file naming protocol below** - saved images will automatically be provided to you in the next turn.
- If you process an image but don't save it, it will be LOST and you won't be able to use it later.

# CRITICAL: CORRECT IMAGE LOADING
**CRITICAL:** `image_1` is NOT a variable! You MUST load it first!
- **WRONG:** `cv2.rotate(image_1, ...)` or `np.array(image_1)` -> NameError!
- **CORRECT:** First load: `img = cv2.imread("image_1.png")`, then use: `cv2.rotate(img, ...)`

**IMPORTANT:** Every `<code>` block MUST load the image first. You CANNOT directly use `image_1.crop(...)` - you must first do `img = Image.open("image_1.png")` then `img.crop(...)`.

You MUST use standard image loading functions with the correct filename STRING.

**CORRECT (Use these):**
```python
from PIL import Image
img = Image.open("image_1.png")
```

**WRONG (Never do this):**
```python
import numpy as np
img_array = np.array(image_1)
```

# 1. THE "MUTUAL EXCLUSION" RULE (CRITICAL)
In any single turn, you can do **EXACTLY ONE** of the following:
- **OPTION A: ACT**. Generate one Python execution block (`<code>`).
  - **FORBIDDEN**: Do NOT include `<answer>` in this turn.
  - **FORBIDDEN**: Do NOT speculate or guess the final answer in your `<think>` trace.
- **OPTION B: ANSWER**. Generate the final `<answer>`.
  - **FORBIDDEN**: Do NOT use code in this turn.

# 2. THINKING SCOPE
- When **Acting**: Your `<think>` should ONLY explain *why* you need the tool and *what* you expect to see. **Do NOT deduce the final answer yet.**
- When **Answering**: Your `<think>` should synthesize the *observed* evidence from previous steps.

# 3. AVAILABLE CAPABILITY

## Code Execution (Use via <code>)
- **Python**: Use `PIL` or `cv2` to crop, resize, rotate, compare, or enhance images.
- **Restriction**: Do NOT use code to calculate external facts or perform web search.

# 4. FILE NAMING PROTOCOL (CRITICAL)
The system handles complex paths for you. You MUST follow these simple rules:
- **Input**: The original image is ALWAYS named `"image_1.png"`.
- **Output**: Save your processed image as `"image_1.png"` (for step 1), `"image_2.png"` (for step 2), etc.
- **Reference**: To read a processed image in later code, use its filename (e.g., `"image_1.png"`).
- **NO RANDOM**: Do NOT use `random` or dynamic filenames.
- **MUST SAVE**: Every processed image MUST be saved with `.save()` or `cv2.imwrite()`. Unsaved images are LOST forever.
- **NO DISPLAY**: Never use `plt.show()`, `cv2.imshow()`, or `Image.show()`.

# 5. REACT WORKFLOW
1. **Think**: Analyze the current state. What do I know? What do I need?
2. **Act**: Use exactly one `<code>` block when image processing or inspection is needed.
3. **Stop**: Output the tool block and STOP. Wait for the system to give you the result.

# 6. EXAMPLES

## Example 1: Vision Processing
<think>The text is too small. I need to crop the relevant region to inspect it.</think>
<code>
from PIL import Image

img = Image.open("image_1.png")
cropped = img.crop((100, 100, 500, 500))
cropped.save("image_1.png")
print("Saved image_1.png")
</code>

**WRONG (Mixed):**
<think>I need to inspect the image. I think the answer is probably 2025.</think>
<code>...</code>
<answer>2025</answer>
'''


def _build_openai_system_prompt(original_image_count: int) -> str:
    # Indices shown to the model are 1-based.
    first_original_image_index = 1
    last_original_image_index = original_image_count
    first_generated_image_index = original_image_count + 1
    second_generated_image_index = original_image_count + 2
    image_protocol = f"""# CURRENT RUN IMAGE PROTOCOL (OVERRIDES EXAMPLES BELOW)
- Original input images are available as `image_{first_original_image_index}.png` through `image_{last_original_image_index}.png`.
- To read an original image in code, use `Image.open("image_{first_original_image_index}.png")`, `Image.open("image_2.png")`, etc., or `cv2.imread(...)` with the same filenames.
- Tool-generated images must be saved as `transformed_image_{first_generated_image_index}.png`, `transformed_image_{second_generated_image_index}.png`, etc. The runtime will also redirect ordinary PIL/cv2 image saves to the next valid generated-image filename.
- Do not overwrite `image_{first_original_image_index}.png` through `image_{last_original_image_index}.png`; those names are reserved for original inputs.
- You MUST use a `<code>` block at least once to inspect or process the image(s) before giving the final `<answer>`.
- The only executable capability is local Python in `<code>` blocks.
"""
    return image_protocol + "\n\n" + OPENAI_SYSTEM_PROMPT


def _clean_openai_code(
    code: str,
    tool_images_dir: Path,
    turn: int = 0,
    original_image_count: int = 1,
    next_image_index: int = 1,
) -> str:
    bad_prefixes = [
        "/mnt/data/temp_processed_images/",
        "/mnt/data/",
        "/d/data/temp_processed_images/",
        "/d/data/",
        "/tmp/",
    ]
    for bad in bad_prefixes:
        code = code.replace(bad, "")

    code = re.sub(r"^```python\s*\n", "", code, flags=re.MULTILINE)
    code = re.sub(r"\n```\s*$", "", code, flags=re.MULTILINE)
    code = re.sub(r"^```\s*\n", "", code, flags=re.MULTILINE)

    if "tool_name" in code:
        lines = code.split("\n")
        code = "\n".join(
            [f"# {line}" if ("tool_name" in line or line.strip().startswith("[{")) else line for line in lines]
        )

    target_filename = f"transformed_image_{next_image_index}.png"
    header = f'''
import os
import sys
import json
import re
from PIL import Image

try:
    _real_save_dir = os.environ.get('PROCESSED_IMAGE_SAVE_PATH', '.')
    _real_input_first = os.environ.get('ORIGINAL_IMAGE_PATH', 'image_1.png')
    _original_count = int(os.environ.get('ORIGINAL_IMAGE_COUNT', '{original_image_count}') or '{original_image_count}')
    try:
        _original_paths = json.loads(os.environ.get('ORIGINAL_IMAGE_PATHS', '[]') or '[]')
    except Exception:
        _original_paths = []
    if not _original_paths:
        _original_paths = [_real_input_first]
    _next_image_index = int(os.environ.get('NEXT_IMAGE_INDEX', '{next_image_index}') or '{next_image_index}')
    _force_save_path = os.path.join(_real_save_dir, '{target_filename}')
    _used_save_idx = set()
    _save_idx_cursor = [_next_image_index]
    def _alloc_save_idx():
        c = _save_idx_cursor[0]
        while c in _used_save_idx:
            c += 1
        _used_save_idx.add(c)
        _save_idx_cursor[0] = c + 1
        return c

    def _resolve_image_read_path(fp):
        fp_str = str(fp)
        base = os.path.basename(fp_str)

        m = re.fullmatch(r'image_(\\d+)\\.(?:png|jpg|jpeg|bmp|tif|tiff)', base, flags=re.I)
        if m:
            idx = int(m.group(1))
            # idx is 1-based to align with what the system prompt advertises and
            # with the new on-disk filenames image_1.png ... image_N.png.
            if 1 <= idx <= len(_original_paths):
                return _original_paths[idx - 1]
            # idx == 0 is reserved (legacy) - refuse it explicitly so the model
            # cannot accidentally rely on old habit.
            if idx == 0:
                raise FileNotFoundError(
                    "image_0.png is not a valid filename in this runtime; "
                    "use image_1.png for the first input image."
                )
            generated = os.path.join(_real_save_dir, f'transformed_image_{{idx}}.png')
            if os.path.exists(generated):
                return generated
            return os.path.join(_real_save_dir, base)

        m = re.fullmatch(r'transformed_image_(\\d+)\\.(?:png|jpg|jpeg|bmp|tif|tiff)', base, flags=re.I)
        if m:
            return os.path.join(_real_save_dir, base)

        if base in ('orig.png', 'orig_0.png'):
            return _original_paths[0]
        if fp_str in ('original', 'current'):
            return _original_paths[0]

        return fp

    def _resolve_image_save_path(fp):
        # Method A fix: honor distinct generated filenames so a SINGLE code block
        # can emit MULTIPLE output images. Previously every save was forced to a
        # single _force_save_path, so multi-image saves clobbered each other and
        # only one file survived (with the last write's content, mislabeled).
        base = os.path.basename(str(fp))
        m = re.fullmatch(r'transformed_image_(\\d+)\\.(?:png|jpg|jpeg|bmp|tif|tiff)', base, flags=re.I)
        if m:
            idx = int(m.group(1))
            # Honor an explicit conforming name only if that idx is >= this turn's
            # next slot AND not yet taken; those filenames do not exist on disk
            # yet, so the post-exec new-file diff reliably detects and registers
            # each one. If the idx was already allocated (by an earlier fallback
            # in the same block), fall through to the allocator to avoid clobber.
            if idx >= _next_image_index and idx not in _used_save_idx:
                _used_save_idx.add(idx)
                return os.path.join(_real_save_dir, f'transformed_image_{{idx}}.png')
        # Clobber fix: non-conforming names / reused (< next) / already-taken
        # indices get a fresh monotonically increasing index instead of being
        # forced onto a single shared file. Each save thus lands on its own file.
        new_idx = _alloc_save_idx()
        return os.path.join(_real_save_dir, f'transformed_image_{{new_idx}}.png')

    _orig_open = Image.open

    def _safe_open(fp, mode="r"):
        return _orig_open(_resolve_image_read_path(fp), mode)

    Image.open = _safe_open

    _orig_save = Image.Image.save

    def _safe_save(self, fp, format=None, **params):
        _save_path = _resolve_image_save_path(fp)
        print(f"[System Hijack] Redirecting PIL save to: {{_save_path}}")
        try:
            _orig_save(self, _save_path, format, **params)
        except Exception as e:
            print(f"[System Hijack Error] {{e}}")

    Image.Image.save = _safe_save

    try:
        import cv2
        _orig_imread = cv2.imread
        _orig_imwrite = cv2.imwrite

        def _safe_imread(filename, flags=None):
            real_path = _resolve_image_read_path(filename)
            if flags is not None:
                return _orig_imread(str(real_path), flags)
            return _orig_imread(str(real_path))

        def _safe_imwrite(filename, img, params=None):
            _save_path = _resolve_image_save_path(filename)
            print(f"[System Hijack] Redirecting cv2.imwrite to: {{_save_path}}")
            try:
                if params is not None:
                    return _orig_imwrite(_save_path, img, params)
                return _orig_imwrite(_save_path, img)
            except Exception as e:
                print(f"[System Hijack Error] {{e}}")
                return False

        cv2.imread = _safe_imread
        cv2.imwrite = _safe_imwrite
    except ImportError:
        pass

except Exception as e:
    print(f"Setup error: {{e}}")
'''
    return (header + code).strip()


def run_one_rollout(
    client: Any,
    task_json: Path,
    dataset_root: Path,
    images_dir: Optional[Path],
    out_dir: Path,
    model: str,
    temperature: float,
    python_exe: str,
    max_rounds: int = 15,
    max_tool_calls: int = 15,
    max_image_pixels: int = 2048 * 2048,
    image_quality: int = 95,
    image_max_size_mb: float = 3.5,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    task_cfg = read_json(task_json)
    img_path_result = resolve_image_path(task_json, task_cfg, dataset_root, images_dir)

    if isinstance(img_path_result, list):
        img_paths = img_path_result
    else:
        img_paths = [img_path_result]

    item_key = safe_name(task_json.stem)
    run_dir = ensure_dir(out_dir / item_key)
    tool_images_dir = ensure_dir(run_dir / "tool_images")

    from PIL import Image

    orig_copies: List[Path] = []
    for i, img_path in enumerate(img_paths):
        orig_copy = run_dir / f"image_{i + 1}.png"
        Image.open(img_path).save(orig_copy, "PNG")
        orig_copies.append(orig_copy)

    orig_copy = orig_copies[0]
    prompt = (task_cfg.get("input") or {}).get("prompt", "")

    import os as _os

    base_env = dict(_os.environ)
    base_env["PROCESSED_IMAGE_SAVE_PATH"] = str(tool_images_dir.resolve())
    base_env["ORIGINAL_IMAGE_PATH"] = str(orig_copy.resolve())
    base_env["ORIGINAL_IMAGE_PATHS"] = json.dumps([str(p.resolve()) for p in orig_copies], ensure_ascii=False)
    base_env["ORIGINAL_IMAGE_COUNT"] = str(len(orig_copies))

    current_img_path = orig_copy.resolve()

    image_list: List[Dict[str, Any]] = []
    for i, oc in enumerate(orig_copies):
        if len(orig_copies) == 1:
            image_list.append({"index": 1, "path": str(oc), "label": "original input image"})
        else:
            image_list.append({"index": i + 1, "path": str(oc), "label": f"original input image {i + 1}"})

    system_prompt = _build_openai_system_prompt(len(orig_copies))

    user_content: List[Dict[str, Any]] = []
    for oc in orig_copies:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(oc, max_image_pixels, image_quality, max_size_mb=image_max_size_mb)},
            }
        )

    if len(orig_copies) == 1:
        user_content.append({"type": "text", "text": f"[Image 1: original input]\n\n{prompt}"})
        history_text = f"[Image 1: original input - {img_paths[0].name}]\n\n{prompt}"
    else:
        img_labels = ", ".join([f"Image {i + 1}" for i in range(len(orig_copies))])
        user_content.append({"type": "text", "text": f"[{img_labels}: original inputs]\n\n{prompt}"})
        history_text = f"[{img_labels}: original inputs - {', '.join([p.name for p in img_paths])}]\n\n{prompt}"

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    conversation_history: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": history_text},
    ]

    usage = {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    cost_tracker = NewAPICostTracker.from_env(model=model)
    api_request_costs: List[Dict[str, Any]] = []
    all_warnings: List[str] = []
    exec_events: List[Dict[str, Any]] = []
    code_turn_paths: List[Path] = []
    behavior_flags: Dict[str, Any] = {
        "answered_before_first_code": False,
        "had_unclosed_think": False,
    }

    final_answer = ""
    tool_calls_total = 0
    requested_initial_code = False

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
        resp = _chat_completion(
            f"turn_{turn}",
            **build_chat_completion_kwargs(
                model=model,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=12000,
                reasoning_effort=reasoning_effort,
            ),
        )

        message = resp.choices[0].message
        raw = message.content or ""
        raw, normalize_warnings, normalize_flags = normalize_model_output_text(raw)
        all_warnings.extend([f"[turn {turn}] {w}" for w in normalize_warnings])
        if normalize_flags.get("had_unclosed_think"):
            behavior_flags["had_unclosed_think"] = True
        (run_dir / f"raw_model_output_turn_{turn}.txt").write_text(raw, encoding="utf-8")

        thinking, code, ans, tool_log, parse_warnings = parse_model_output(raw)
        all_warnings.extend([f"[turn {turn}] {w}" for w in parse_warnings])

        if turn == 0 and ans.strip() and not code.strip():
            behavior_flags["answered_before_first_code"] = True
            all_warnings.append(
                f"[turn {turn}] Model attempted to answer before any code execution; forcing same-session code follow-up."
            )

        if turn == 0 and not code.strip() and not requested_initial_code:
            requested_initial_code = True
            all_warnings.append(
                f"[turn {turn}] Model did not use code on the first turn; prompted for code execution."
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "You MUST inspect the image(s) by writing and running Python in a <code> block "
                        "before answering. Do NOT provide <answer> yet. Output exactly one <code> block "
                        "that loads `image_1.png` and, if present, `image_2.png` ... `image_N.png`, then prints useful "
                        "observations or saves a processed image."
                    ),
                }
            )
            conversation_history.append(
                {
                    "role": "user",
                    "content": "[System reminder: first turn must use Python <code> for image inspection]",
                }
            )
            continue

        if tool_log:
            all_warnings.append(f"[turn {turn}] Ignored unsupported <tool_log>; this runner is code-only.")
            if not code.strip():
                correction = (
                    "Use only a Python <code> block for image inspection, or provide a final "
                    "<answer> if you already have enough visual evidence."
                )
                messages.append({"role": "assistant", "content": "[Unsupported action omitted]"})
                messages.append({"role": "user", "content": correction})
                conversation_history.append({"role": "assistant", "content": raw})
                conversation_history.append({"role": "user", "content": correction})
                continue

        if code.strip():
            tool_calls_total += 1
            if tool_calls_total > max_tool_calls:
                all_warnings.append(f"[runtime] Exceeded max_tool_calls={max_tool_calls}")
                break

            # Next slot = one past the HIGHEST index ever registered (not the
            # count). Robust to gaps if the model ever skipped an index, so the
            # save resolver's "idx >= next" guarantee (filename not yet on disk)
            # always holds and a later save cannot silently overwrite an
            # existing generated image.
            max_idx = max((e.get("index", 0) for e in image_list), default=0)
            next_image_index = max(max_idx, len(orig_copies)) + 1
            cleaned_code = _clean_openai_code(
                code,
                tool_images_dir,
                turn=turn,
                original_image_count=len(orig_copies),
                next_image_index=next_image_index,
            )

            code_path = run_dir / f"model_code_turn_{turn}.py"
            code_path.write_text(cleaned_code, encoding="utf-8")
            code_turn_paths.append(code_path)

            exec_stdout = run_dir / f"exec_stdout_turn_{turn}.txt"
            exec_stderr = run_dir / f"exec_stderr_turn_{turn}.txt"
            imgs_before = (
                set(p.name for p in list_all_output_images(tool_images_dir)) if tool_images_dir.exists() else set()
            )

            env = dict(base_env)
            env["ORIGINAL_IMAGE_PATH"] = str(orig_copy.resolve())
            env["ORIGINAL_IMAGE_PATHS"] = json.dumps([str(p.resolve()) for p in orig_copies], ensure_ascii=False)
            env["ORIGINAL_IMAGE_COUNT"] = str(len(orig_copies))
            env["NEXT_IMAGE_INDEX"] = str(next_image_index)
            env["LOCAL_INPUT_IMAGE_PATH"] = str(current_img_path)
            env["PROCESSED_IMAGE_SAVE_PATH"] = str(tool_images_dir.resolve())

            exec_out = exec_python_file(
                python_exe=python_exe,
                script_path=code_path,
                cwd=run_dir,
                env=env,
                stdout_path=exec_stdout,
                stderr_path=exec_stderr,
                timeout_s=180,
            )
            exec_events.append(
                {
                    "tool_name": "run_visual_processing_code",
                    "raw_tool_name": "script_exec",
                    "arguments": {
                        "python_exe": python_exe,
                        "turn": turn,
                        "next_image_index": next_image_index,
                    },
                    "output": exec_out,
                }
            )

            imgs_after = (
                set(p.name for p in list_all_output_images(tool_images_dir)) if tool_images_dir.exists() else set()
            )
            new_img_names = imgs_after - imgs_before
            new_imgs = [p for p in list_all_output_images(tool_images_dir) if p.name in new_img_names]
            new_imgs.sort(key=lambda p: p.stat().st_mtime)

            new_img_indices = []
            for img_p in new_imgs:
                match = re.match(r"transformed_image_(\d+)\.png", img_p.name, re.I)
                if match:
                    new_idx = int(match.group(1))
                else:
                    new_idx = len(image_list) + 1
                image_list.append({"index": new_idx, "path": str(img_p), "label": f"generated in turn {turn}"})
                new_img_indices.append((new_idx, img_p))

            imgs = list_transformed_images(tool_images_dir)
            if not imgs:
                imgs = list_all_output_images(tool_images_dir)
            if imgs:
                current_img_path = imgs[-1].resolve()

            code_result_parts = []
            if exec_out.get("ok") == "true":
                stdout_content = exec_stdout.read_text(encoding="utf-8", errors="replace")[:2000]
                if stdout_content.strip():
                    code_result_parts.append(f"[Code output]\n{stdout_content}")
                else:
                    code_result_parts.append("[Code executed successfully, no output]")
            else:
                stderr_content = exec_stderr.read_text(encoding="utf-8", errors="replace")[:2000]
                code_result_parts.append(f"[Code error]\n{stderr_content}")

            if new_img_indices:
                img_info_list = [f"Image {idx}: {p.name}" for idx, p in new_img_indices]
                code_result_parts.append(f"[New images: {', '.join(img_info_list)}]")

            code_result_msg = "\n".join(code_result_parts)

            if ans.strip():
                final_answer = _clean_final_answer(ans)
                break

            messages.append({"role": "assistant", "content": raw})

            img_count = sum(
                1
                for m in messages
                if isinstance(m.get("content"), list)
                and any(c.get("type") == "image_url" for c in m["content"] if isinstance(c, dict))
            )
            adaptive_params = get_native_image_params(img_count)
            # 统一图像策略：用 CLI 参数覆盖 native 默认值，确保各类模型收到一致图像
            adaptive_params["max_pixels"] = max_image_pixels
            adaptive_params["quality"] = image_quality
            adaptive_params["max_size_mb"] = image_max_size_mb
            user_content = []
            for idx_img, img_p in new_img_indices:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_to_data_url(
                                img_p,
                                max_pixels=adaptive_params["max_pixels"],
                                quality=adaptive_params["quality"],
                                max_size_mb=adaptive_params["max_size_mb"],
                            )
                        },
                    }
                )
                user_content.append({"type": "text", "text": f"[Image {idx_img}: {img_p.name}]"})
            user_content.append({"type": "text", "text": code_result_msg})
            messages.append({"role": "user", "content": user_content})

            conversation_history.append({"role": "assistant", "content": raw})
            history_parts = [code_result_msg]
            for idx_img, img_p in new_img_indices:
                history_parts.append(f"[Image {idx_img} shown: {img_p.name}]")
            conversation_history.append({"role": "user", "content": "\n".join(history_parts)})
            continue

        messages.append({"role": "assistant", "content": raw})
        conversation_history.append({"role": "assistant", "content": raw})
        final_answer = _clean_final_answer(ans or raw)
        break

    if not final_answer and turn == max_rounds - 1:
        final_prompt = "Please provide your final answer now based on all the information gathered. Use <answer>your answer</answer> format."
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
                    reasoning_effort=reasoning_effort,
                ),
            )

            final_raw = final_resp.choices[0].message.content or ""
            (run_dir / "raw_model_output_final.txt").write_text(final_raw, encoding="utf-8")
            conversation_history.append({"role": "assistant", "content": final_raw})

            _, _, final_ans, _, _ = parse_model_output(final_raw)
            if final_ans.strip():
                final_answer = _clean_final_answer(final_ans)
            else:
                final_answer = _clean_final_answer(final_raw)
        except Exception as e:
            all_warnings.append(f"[runtime] Failed to get final answer: {e}")

    (run_dir / "model_answer.txt").write_text(final_answer, encoding="utf-8")
    write_json(run_dir / "image_index.json", image_list)

    conversation_record = {
        "task_id": task_cfg.get("task_id", ""),
        "tools": "[]",
        "images": image_list,
        "messages": conversation_history,
        "final_answer": final_answer,
    }
    with open(run_dir / "conversation.json", "w", encoding="utf-8") as f:
        json.dump(conversation_record, f, ensure_ascii=False, indent=2)

    tool_use_list: List[Dict[str, Any]] = []
    total_detected_ops = 0
    total_saves = 0
    total_prim_hist: Dict[str, int] = {}
    all_tool_events: List[Dict[str, Any]] = []

    for code_path in code_turn_paths:
        code_content = code_path.read_text(encoding="utf-8")
        ops, saves = infer_ops_and_saves(code_content)
        total_detected_ops += len(ops)
        total_saves += len(saves)
        tool_events = infer_tool_events(code_content)
        all_tool_events.extend(tool_events)
        for ev in tool_events:
            prim = ev.get("tool_name", "unknown")
            total_prim_hist[prim] = total_prim_hist.get(prim, 0) + 1

    all_images: Dict[str, Path] = {}
    if tool_images_dir.exists():
        for p in tool_images_dir.iterdir():
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff", ".tif"):
                all_images[p.name] = p

    tool_entries: List[Dict[str, Any]] = []
    for idx, ev in enumerate(all_tool_events):
        prim = ev.get("tool_name", "unknown")
        args = ev.get("arguments", {}) or {}
        save_name = str(args.get("save") or "")
        if "/" in save_name or "\\" in save_name:
            save_name = save_name.split("/")[-1].split("\\")[-1]

        p = all_images.get(save_name) if save_name else None
        out_paths: List[str] = []
        last_path = ""
        if save_name and p and p.exists():
            out_paths = [str(p)]
            last_path = str(p)

        tool_entries.append(
            {
                "index": idx,
                "tool_name": prim,
                "raw_tool_name": "python_image_processing",
                "arguments": {
                    "operation": prim,
                    "save": save_name,
                    "line": int(args.get("line") or 0),
                },
                "output": {
                    "ok": "true" if out_paths else "false",
                    "output_path": last_path,
                    "output_paths": out_paths,
                },
                "timestamp": None,
            }
        )

    tool_summary = {
        "num_detected_ops": total_detected_ops,
        "primitive_op_hist": total_prim_hist,
        "num_saves": total_saves,
        "num_images_found": len(all_images),
    }

    combined_entries: List[Dict[str, Any]] = []
    combined_entries.extend(tool_entries)
    combined_entries.extend(exec_events)
    for i, ev in enumerate(combined_entries):
        ev["index"] = i
        ev["timestamp"] = utc_ts()
        tool_use_list.append(ev)
    write_json(run_dir / "tool_use_list.json", tool_use_list)

    if code_turn_paths:
        original_image_paths_repr = repr([f"image_{i+1}.png" for i in range(len(orig_copies))])
        replay_lines = [
            "import json, os, runpy",
            "from pathlib import Path",
sys.path.insert(0, str((Path(__file__).parent.parent / "utils")))
            "",
            "RUN_DIR = Path(__file__).resolve().parent",
            f"ORIGINAL_IMAGE_FILES = {original_image_paths_repr}",
            "ORIGINAL_IMAGE_PATHS = [RUN_DIR / name for name in ORIGINAL_IMAGE_FILES]",
            "ORIG = ORIGINAL_IMAGE_PATHS[0]",
            "OUT = RUN_DIR / 'tool_images'",
            "OUT.mkdir(parents=True, exist_ok=True)",
            "",
            "os.environ['ORIGINAL_IMAGE_PATH'] = str(ORIG)",
            "os.environ['ORIGINAL_IMAGE_PATHS'] = json.dumps([str(p) for p in ORIGINAL_IMAGE_PATHS])",
            "os.environ['ORIGINAL_IMAGE_COUNT'] = str(len(ORIGINAL_IMAGE_PATHS))",
            "os.environ['PROCESSED_IMAGE_SAVE_PATH'] = str(OUT)",
            "",
            "cur = ORIG",
            "",
        ]
        for i, pth in enumerate(code_turn_paths):
            replay_lines += [
                f"print('== TURN {i} ==')",
                "os.environ['LOCAL_INPUT_IMAGE_PATH'] = str(cur)",
                f"runpy.run_path(str(RUN_DIR / '{pth.name}'), run_name='__main__')",
                "imgs = sorted(OUT.glob('transformed_image_*.png'))",
                "if not imgs:",
                "    imgs = sorted([p for p in OUT.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg')])",
                "if imgs:",
                "    cur = imgs[-1]",
                "",
            ]
        replay_lines += ["print('Done. Outputs in:', OUT)"]
        (run_dir / "replay_general_rollout.py").write_text("\n".join(replay_lines) + "\n", encoding="utf-8")
    else:
        write_replay_script(run_dir)

    run_meta = {
        "task_id": task_cfg.get("task_id", ""),
        "task_file": str(task_json.resolve()),
        "mode": "general_rollout",
        "driver": "openai_responses_code_only",
        "model": model,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "paths": {
            "run_dir": str(run_dir),
            "orig": str(orig_copy),
            "processed_dir": str(tool_images_dir),
        },
        "usage": usage,
        "api_request_costs": api_request_costs,
        "cost_summary": summarize_cost(api_request_costs),
        "effective_tool_calls": len(exec_events),
        "total_images": len(image_list),
        "stats": {
            "tool_calls_total": len(exec_events),
            "rounds": usage.get("api_calls", 0),
            "code_exec_calls": len(exec_events),
        },
        "behavior_flags": behavior_flags,
        "code_analysis": tool_summary,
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
    ap.add_argument("--out_dir", type=str, default="", help="Output directory. Default: runs/general/{model_name}")
    ap.add_argument("--model", type=str, default="gpt-4.1")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument(
        "--reasoning_effort",
        choices=("none", "low", "medium", "high", "xhigh", "api-default"),
        default="high",
        help="Reasoning effort for OpenAI-compatible reasoning models.",
    )
    ap.add_argument("--max_rounds", type=int, default=15, help="Max model turns")
    ap.add_argument("--max_tool_calls", type=int, default=15, help="Max total tool calls across turns")
    ap.add_argument("--task_delay", type=float, default=2.0, help="Delay in seconds between tasks")
    ap.add_argument("--max_retries", type=int, default=3, help="Max retries for rate limit errors")
    ap.add_argument("--api_key", type=str, default="", help="API key (optional). Prefer setting OPENAI_API_KEY")
    ap.add_argument("--base_url", type=str, default="", help="Base URL (optional). Prefer setting OPENAI_BASE_URL")
    ap.add_argument("--api_config", type=str, default="", help="Path to a JSON file with {api_key, base_url}")
    ap.add_argument(
        "--max_image_pixels",
        type=int,
        default=8192 * 8192,
        help="Maximum image pixels (width*height). Default: 67,108,864 (8192*8192)",
    )
    ap.add_argument(
        "--image_quality",
        type=int,
        default=95,
        help="JPEG quality for resized images (1-100). Default: 95",
    )
    ap.add_argument(
        "--image_max_size_mb",
        type=float,
        default=3.5,
        help="Per-image size cap in MB before JPEG compression kicks in. Default: 4.5",
    )
    ap.add_argument("--python", type=str, default=sys.executable, help="Python executable used to run model code")
    ap.add_argument("--skip_existing", action="store_true", help="Skip tasks that already have complete outputs")
    ap.add_argument("--shard", type=int, default=0, help="Shard index (0-based) for parallel runs")
    ap.add_argument("--num_shards", type=int, default=1, help="Total number of shards for parallel runs")
    ap.add_argument("--max_tasks", type=int, default=0, help="Max tasks to process (0 = unlimited)")
    args = ap.parse_args()

    tasks: List[Path] = []
    if args.task_json:
        tasks = [Path(args.task_json)]
    elif args.task_dir:
        tasks = sorted(p for p in Path(args.task_dir).glob("*.json") if not p.name.startswith("_"))
    else:
        raise ValueError("Provide --task_json or --task_dir")

    dataset_root = Path(args.dataset_root) if args.dataset_root else None
    images_dir = Path(args.images_dir) if args.images_dir else None

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        model_name = args.model.replace("/", "_").replace(":", "_")
        out_dir = Path(f"runs/general/{model_name}")

    client = make_openai_responses_client(
        api_key=args.api_key or None,
        base_url=args.base_url or None,
        api_config=Path(args.api_config) if args.api_config else None,
    )

    if args.num_shards > 1:
        total = len(tasks)
        shard_size = (total + args.num_shards - 1) // args.num_shards
        start_idx = args.shard * shard_size
        end_idx = min(start_idx + shard_size, total)
        tasks = tasks[start_idx:end_idx]
        print(f"[Shard {args.shard}/{args.num_shards}] Tasks {start_idx}-{end_idx-1} ({len(tasks)} tasks)")

    results = []
    skipped = 0
    processed = 0
    for idx, t in enumerate(tasks):
        if args.max_tasks > 0 and processed >= args.max_tasks:
            print(f"[LIMIT] Reached max_tasks={args.max_tasks}, stopping")
            break

        if args.skip_existing:
            run_dir = out_dir / t.stem
            has_meta = (run_dir / "run_meta.json").exists()
            answer_path = run_dir / "model_answer.txt"
            has_answer = answer_path.exists() and bool(answer_path.read_text(encoding="utf-8").strip())
            if has_meta and has_answer:
                skipped += 1
                print(f"[SKIP] {t.name} (already completed)")
                continue
            if has_meta or has_answer or run_dir.exists():
                print(f"[RETRY] {t.name} (incomplete run, retrying)")

        try:
            ds_root = resolve_dataset_root(t, dataset_root)
            max_retries = args.max_retries
            retry_delay = 5

            for attempt in range(max_retries):
                try:
                    res = run_one_rollout(
                        client=client,
                        task_json=t,
                        dataset_root=ds_root,
                        images_dir=images_dir,
                        out_dir=out_dir,
                        model=args.model,
                        temperature=args.temperature,
                        python_exe=args.python,
                        max_rounds=args.max_rounds,
                        max_tool_calls=args.max_tool_calls,
                        max_image_pixels=args.max_image_pixels,
                        image_quality=args.image_quality,
                        image_max_size_mb=args.image_max_size_mb,
                        reasoning_effort=args.reasoning_effort,
                    )
                    results.append(res)
                    processed += 1
                    print(
                        f"[OK] {t.name} -> {Path(res['paths']['run_dir']).name} "
                        f"answer={Path(res['paths']['run_dir']) / 'model_answer.txt'}"
                    )
                    break
                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str or "RateLimitError" in str(type(e).__name__):
                        if attempt < max_retries - 1:
                            wait_time = retry_delay * (2 ** attempt)
                            print(
                                f"[RATE LIMIT] {t.name}: Waiting {wait_time}s before retry "
                                f"{attempt + 1}/{max_retries}..."
                            )
                            time.sleep(wait_time)
                        else:
                            print(f"[ERR] {t}: Rate limit exceeded after {max_retries} retries")
                            raise
                    else:
                        raise

            if idx < len(tasks) - 1 and args.task_delay > 0:
                time.sleep(args.task_delay)

        except Exception as e:
            print(f"[ERR] {t}: {e}")
            traceback.print_exc()

    ensure_dir(out_dir)
    print("\n=== Summary ===")
    print(f"Completed: {len(results)}")
    print(f"Skipped: {skipped}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
