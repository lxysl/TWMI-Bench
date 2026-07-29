#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepEyes Local Model Runner for Atomic Tools Mode
Adapted from run_atomic_tools_openai.py to use local DeepEyes model
"""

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

import torch
import warnings
from transformers import AutoProcessor
from PIL import Image

# Suppress warnings
warnings.filterwarnings("ignore", message=".*torch_dtype.*deprecated.*")
warnings.filterwarnings("ignore", message=".*AutoModelForVision2Seq.*deprecated.*")
warnings.filterwarnings("ignore", message=".*fast processor.*")
warnings.filterwarnings("ignore", message=".*model of type.*")

# Try to import the correct model class
try:
    from transformers import Qwen2_5_VLForConditionalGeneration
    MODEL_CLASS = Qwen2_5_VLForConditionalGeneration
except ImportError:
    try:
        from transformers import Qwen2VLForConditionalGeneration
        MODEL_CLASS = Qwen2VLForConditionalGeneration
    except ImportError:
        from transformers import AutoModelForVision2Seq
        MODEL_CLASS = AutoModelForVision2Seq

from atomic_tool_registry import (
    AtomicState,
    execute_tool_call,
    get_image_tool_names,
)
from atomic_toolbox_multi import MultiToolInputError
from atomic_toolbox_tool_search import (
    TOOL_SEARCH_NAME,
    build_default_atomic_tools_schema,
    build_xml_search_response,
    get_default_tool_names,
    get_tool_schema_by_name,
    search_atomic_tools,
)
from common_utils import ensure_dir, read_json, write_json, image_to_data_url, utc_ts, get_native_image_params
from dataset_utils import resolve_dataset_root, resolve_image_path

IMAGE_TOOLS = set(get_image_tool_names())
DEFAULT_TOOL_NAMES = get_default_tool_names()
DEFAULT_TOOL_NAME_SET = set(DEFAULT_TOOL_NAMES)

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_ANSWER_UNCLOSED_RE = re.compile(r"<answer>(.*)", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_TOOL_LOG_RE = re.compile(r"<tool_log>.*?</tool_log>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_TAG_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_TAG_RE = re.compile(r"</think>", re.IGNORECASE)
_LOCAL_XML_TAG_RE = re.compile(r"</?(?:answer|body|html)>", re.IGNORECASE)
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
    raw = text or ""
    match = _ANSWER_RE.search(raw)
    if match:
        return _clean_answer_text(match.group(1))

    unclosed = _ANSWER_UNCLOSED_RE.search(raw)
    if unclosed:
        return _clean_answer_text(unclosed.group(1))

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


COMPACT_DEEPEYES_SYSTEM_PROMPT_TEMPLATE = r'''You are a multimodal reasoning agent that solves visual questions step by step.

You start with a compact callable tool set:
- tool_search: search for specialized image tools and make returned tools callable in later turns.
- get_image_size, crop, zoom_in, resize, rotate, flip, autocontrast, sharpen
- multi_concat, multi_absdiff

You may still call tool_search to look up usage of any default tool, but their schemas are already documented below, so additional searching is usually unnecessary unless you are unsure how to use them.

For specialized operations such as edge detection, thresholding, contours, color masks, template matching, alignment, optical flow, or stitching, call tool_search first. Do not call a specialized tool until tool_search has returned it.

There is no generic `count` tool or `count` namespace. If you need counting, search for tools related to connected components, contours, Hough circles/lines, grid-based localization, or marker-based watershed instead.

## Image Management

- Original input images use the indices shown in the user message.
- Image 1 - {last_original_image_index} = original input image
- Image {first_generated_image_index}, {second_generated_image_index}, {third_generated_image_index} ... = processed images created by image tools
- Each image tool creates a NEW image with the next available index.
- tool_search returns text only and does not create an image.

## Response Format

Use <think></think> for tool calls:
<think>
Your reasoning. What do you see? What do you need to do next?
</think>

Use <tool_log></tool_log> for tool calls:
<tool_log>
[
  {{"tool_name": "tool_search", "arguments": {{"query": "edge detection", "max_results": 5, "category": "single"}}}},
  {{"tool_name": "get_image_size", "arguments": {{"image_index": 1, "param": {{}}, "label": "Probe original image dimensions."}}}}
]
</tool_log>

Use <answer></answer> only when you are done:
<answer>
Your final answer.
</answer>

(**If you use <tool_log>, do NOT include <answer> in the same response.**)

## Critical Rules

1. If you use <tool_log>, do not include <answer> in the same response.
2. Wait for tool observations before answering.
3. Use the right image_index. Original images are first; generated images are appended.
4. Crop and zoom_in require absolute pixel coordinates: param MUST be {{"x1": ..., "y1": ..., "x2": ..., "y2": ...}}, where (x1, y1) is the inclusive top-left and (x2, y2) is the exclusive bottom-right; constraints: 0 <= x1 < x2 <= image_width, 0 <= y1 < y2 <= image_height. If the image dimensions are unknown, call get_image_size first.
5. Always inspect with tools instead of guessing.
6. Tool calls count toward the tool budget, including tool_search.
7. Do not call tools outside the compact set unless tool_search returned them earlier.

## Default Callable Tool Reference

**tool_search** - Searches the local atomic image-tool catalog by natural-language intent. Returns up to five relevant tools and their full callable schemas. Returned tools become callable in later turns after you observe the search result. This tool returns text only and does not create an image.
```
<tool_log>
[{{"tool_name": "tool_search", "arguments": {{"query": "edge detection and contours", "max_results": 5, "category": "single"}}}}]
</tool_log>
```
- `query` (`string`, required): Natural-language or keyword description of the needed image operation.
- `max_results` (`integer`, optional): Maximum number of tools to return. Defaults to 5 and is capped at 5.
- `category` (`string`, optional): Restrict search to 'single', 'multi', or 'any'. Default: 'any'.

**get_image_size** - Returns the actual pixel dimensions (width, height) of the image at image_index. Call this before crop / zoom_in if you do not already know the image size. Does not modify or generate any image.
```
<tool_log>
[{{"tool_name": "get_image_size", "arguments": {{"image_index": 1, "param": {{}}, "label": "Probe original image dimensions."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to inspect in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): No operation-specific fields; pass an empty object `{{}}`.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**crop** - Crops a rectangular region from the image using absolute pixel coordinates {{x1, y1, x2, y2}}. Top-left is (x1, y1) inclusive; bottom-right is (x2, y2) exclusive.
```
<tool_log>
[{{"tool_name": "crop", "arguments": {{"image_index": 1, "param": {{"x1": 214, "y1": 87, "x2": 902, "y2": 615}}, "label": "Crop the central-left region of interest."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.x1` (`integer`, required): Top-left pixel x of the rectangle (absolute pixels). Must satisfy 0 <= x1 < x2 <= image_width.
- `param.y1` (`integer`, required): Top-left pixel y of the rectangle (absolute pixels). Must satisfy 0 <= y1 < y2 <= image_height.
- `param.x2` (`integer`, required): Bottom-right pixel x of the rectangle (absolute pixels, exclusive). Must satisfy x1 < x2 <= image_width.
- `param.y2` (`integer`, required): Bottom-right pixel y of the rectangle (absolute pixels, exclusive). Must satisfy y1 < y2 <= image_height.
- `label` (`string`, optional): Optional description for why this tool call is being made.
- If you do not know the image dimensions, call get_image_size first.

**zoom_in** - Zooms into a rectangular region using absolute pixel coordinates {{x1, y1, x2, y2}} and optionally resizes the cropped region.
```
<tool_log>
[{{"tool_name": "zoom_in", "arguments": {{"image_index": 1, "param": {{"x1": 214, "y1": 87, "x2": 902, "y2": 615, "scale": 2.0}}, "label": "Zoom into the central region."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.x1` (`integer`, required): Top-left pixel x of the zoom region (absolute pixels). Must satisfy 0 <= x1 < x2 <= image_width.
- `param.y1` (`integer`, required): Top-left pixel y of the zoom region (absolute pixels). Must satisfy 0 <= y1 < y2 <= image_height.
- `param.x2` (`integer`, required): Bottom-right pixel x of the zoom region (absolute pixels, exclusive). Must satisfy x1 < x2 <= image_width.
- `param.y2` (`integer`, required): Bottom-right pixel y of the zoom region (absolute pixels, exclusive). Must satisfy y1 < y2 <= image_height.
- `param.scale` (`number`, optional): Optional scale factor for resizing the cropped region. Must be > 0 and <= 10.
- `param.target_width` (`integer`, optional): Optional target output width in pixels. Use together with target_height or defaults to the crop width.
- `param.target_height` (`integer`, optional): Optional target output height in pixels. Use together with target_width or defaults to the crop height.
- `label` (`string`, optional): Optional description for why this tool call is being made.
- If you do not know the image dimensions, call get_image_size first.

**resize** - Resizes the image to specified dimensions, by an arbitrary scale factor, or by a preset scale (half or double). You can specify any positive integer width and height (recommended range: 1-10000 pixels). Returns detailed size information including original and new dimensions.
```
<tool_log>
[{{"tool_name": "resize", "arguments": {{"image_index": 1, "param": {{"scale": 0.5}}, "label": "Downsample the image to half size."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- Required combination for `param`: provide `param.width` and `param.height`, or `param.scale`, or `param.preset`.
- `param.width` (`integer`, conditionally required): Target output width in pixels when not using scale or preset. Must be positive; use together with height.
- `param.height` (`integer`, conditionally required): Target output height in pixels when not using scale or preset. Must be positive; use together with width.
- `param.scale` (`number`, conditionally required): Multiplicative resize factor applied to both dimensions. Values below 1 shrink the image; values above 1 enlarge it. Examples: 0.5, 1.5, 2.0.
- `param.preset` (`string`, conditionally required): Convenience resize preset. Use 'half' to downsample to 50% or 'double' to enlarge to 200%.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**rotate** - Rotates the image by specified angle in degrees (clockwise). Supports arbitrary angles (e.g., 45, 90, 180, 270, etc.). The output image will be resized to fit the entire rotated content. Returns rotation details including angle, center point, and size changes.
```
<tool_log>
[{{"tool_name": "rotate", "arguments": {{"image_index": 1, "param": {{"angle": 90}}, "label": "Rotate 90 degrees clockwise."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.angle` (`number`, required): Rotation angle in degrees (clockwise). Can be any number, e.g., 45, 90, 180, 270, etc.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**flip** - Flips the image horizontally, vertically, or in both directions.
```
<tool_log>
[{{"tool_name": "flip", "arguments": {{"image_index": 1, "param": {{"direction": "horizontal"}}, "label": "Mirror the image left to right."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.direction` (`string`, optional): Flip direction: 'horizontal' mirrors left-right, 'vertical' mirrors top-bottom, and 'both' applies both axes.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**autocontrast** - Applies automatic contrast stretching by clipping a configurable percentage from the low and high ends of each channel histogram.
```
<tool_log>
[{{"tool_name": "autocontrast", "arguments": {{"image_index": 1, "param": {{"cutoff": 1.0}}, "label": "Stretch contrast after clipping one percent of extremes."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.cutoff` (`number`, optional): Percentage clipped from the low and high ends of each channel histogram before stretching contrast. Higher values increase contrast but may lose highlights/shadows. Default: 0.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**sharpen** - Sharpens the image using an unsharp-mask style blend. Useful for enhancing local edges and fine detail.
```
<tool_log>
[{{"tool_name": "sharpen", "arguments": {{"image_index": 1, "param": {{"strength": 1.5}}, "label": "Sharpen local edges and details."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.strength` (`number`, optional): Amount of unsharp-mask sharpening to apply. 0 leaves the image unchanged; higher values enhance edges but can create halos. Default: 1.0, range: 0-5.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_concat** - Concatenates multiple images along one axis for visualization or report layout.
```
<tool_log>
[{{"tool_name": "multi_concat", "arguments": {{"image_indices": [1, 2], "param": {{"axis": "horizontal", "resize_mode": "match_min_height", "pad_value": [0, 0, 0]}}, "label": "Place two images side by side for comparison."}}}}]
</tool_log>
```
- `image_indices` (`array[integer]`, required): Ordered list of image indices to concatenate. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.axis` (`string`, required): Concatenation direction. 'horizontal' places images left-to-right; 'vertical' stacks images top-to-bottom. Default: 'horizontal'.
- `param.resize_mode` (`string`, optional): Resize strategy before concatenation. Default: 'none'. For horizontal concat use 'none|match_min_height|match_max_height|first_image'; for vertical concat use 'none|match_min_width|match_max_width|first_image'.
- `param.pad_value` (`array[number]`, optional): Padding color as [B, G, R] used when resize_mode='none' and image sizes do not match along the cross-axis. Default: black.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_absdiff** - Computes the absolute per-pixel difference between two aligned images using cv2.absdiff.
```
<tool_log>
[{{"tool_name": "multi_absdiff", "arguments": {{"image_a_index": 1, "image_b_index": 2, "param": {{"threshold": 30, "output_format": "both"}}, "label": "Visualize absolute changes between two aligned images."}}}}]
</tool_log>
```
- `image_a_index` (`integer`, required): Index of the first input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `image_b_index` (`integer`, required): Index of the second input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.threshold` (`number`, optional): Optional grayscale difference cutoff for producing a binary change mask. Pixels with absolute difference above this value become foreground.
- `param.output_format` (`string`, optional): Output format when threshold is provided: 'image' returns the absolute-difference image, 'mask' returns the binary change mask, and 'both' concatenates both views. Default: 'image'.
- `label` (`string`, optional): Optional description for why this tool call is being made.'''


def build_system_prompt(original_image_count: int) -> str:
    # Indices shown to the model are 1-based.
    last_original_image_index = original_image_count
    first_generated_image_index = original_image_count + 1
    second_generated_image_index = original_image_count + 2
    third_generated_image_index = original_image_count + 3

    return COMPACT_DEEPEYES_SYSTEM_PROMPT_TEMPLATE.format(
        last_original_image_index=last_original_image_index,
        first_generated_image_index=first_generated_image_index,
        second_generated_image_index=second_generated_image_index,
        third_generated_image_index=third_generated_image_index,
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


# ============================================================================
# DeepEyes Model Wrapper (OpenAI-compatible interface)
# ============================================================================

class DeepEyesModelWrapper:
    """Wrapper for DeepEyes model to provide OpenAI-compatible interface"""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        """Initialize DeepEyes model"""
        print(f"Loading DeepEyes model from {model_path}...")
        
        # Load processor
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        # Load model
        self.model = MODEL_CLASS.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        self.model.eval()
        self.device = device
        print(f"DeepEyes model loaded successfully! (using {MODEL_CLASS.__name__})")
    
    def chat_completions_create(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 4000,
        **kwargs
    ):
        """OpenAI-compatible chat completion interface"""
        
        # Convert OpenAI message format to Qwen format
        messages_for_processor = []
        all_images = []
        
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            
            if role == "system":
                messages_for_processor.append({
                    "role": "system",
                    "content": content if isinstance(content, str) else ""
                })
            
            elif role == "user":
                if isinstance(content, str):
                    messages_for_processor.append({
                        "role": "user",
                        "content": content
                    })
                elif isinstance(content, list):
                    user_content = []
                    for item in content:
                        if isinstance(item, dict):
                            if item.get("type") == "image_url":
                                image_url = item.get("image_url", {}).get("url", "")
                                if image_url.startswith("data:image"):
                                    import base64
                                    import io
                                    header, data = image_url.split(",", 1)
                                    img_data = base64.b64decode(data)
                                    img = Image.open(io.BytesIO(img_data))
                                    all_images.append(img)
                                    user_content.append({"type": "image", "image": img})
                            elif item.get("type") == "text":
                                text_content = item.get('text', '')
                                if text_content:
                                    user_content.append({"type": "text", "text": text_content})
                    
                    if user_content:
                        messages_for_processor.append({
                            "role": "user",
                            "content": user_content
                        })
            
            elif role == "assistant":
                if isinstance(content, str) and content:
                    messages_for_processor.append({
                        "role": "assistant",
                        "content": content
                    })
        
        # Use apply_chat_template
        text = self.processor.apply_chat_template(
            messages_for_processor,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Prepare inputs
        if all_images:
            inputs = self.processor(
                text=[text],
                images=all_images,
                return_tensors="pt",
                padding=True
            ).to(self.model.device)
        else:
            inputs = self.processor(
                text=[text],
                return_tensors="pt",
                padding=True
            ).to(self.model.device)
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )
        
        # Decode response
        generated_text = self.processor.batch_decode(
            outputs[:, inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )[0]
        
        # Create OpenAI-compatible response object
        class Message:
            def __init__(self, content):
                self.content = content
                self.tool_calls = None
        
        class Choice:
            def __init__(self, message):
                self.message = message
        
        class Usage:
            def __init__(self):
                self.prompt_tokens = 0
                self.completion_tokens = 0
                self.total_tokens = 0
        
        class Response:
            def __init__(self, content):
                self.choices = [Choice(Message(content))]
                self.usage = Usage()
        
        return Response(generated_text)


class DeepEyesClient:
    """OpenAI-compatible client wrapper for DeepEyes model"""
    
    def __init__(self, model_wrapper: DeepEyesModelWrapper):
        self.model_wrapper = model_wrapper
        self.chat = self
        self.completions = self
    
    def create(self, **kwargs):
        """OpenAI-compatible create method"""
        return self.model_wrapper.chat_completions_create(**kwargs)


def make_deepeyes_client(model_path: str, device: str = "cuda") -> DeepEyesClient:
    """Create a DeepEyes client with OpenAI-compatible interface"""
    wrapper = DeepEyesModelWrapper(model_path, device)
    return DeepEyesClient(wrapper)


def parse_tool_log(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse <tool_log> XML block and return (tool_list, warnings)."""
    import re
    warnings = []
    
    # Extract tool_log block
    tool_log_re = re.compile(r"<tool_log>(.*?)</tool_log>", re.IGNORECASE | re.DOTALL)
    match = tool_log_re.search(text or "")
    
    if not match:
        return [], []
    
    raw = match.group(1).strip()
    if not raw:
        return [], []
    
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            # Flatten if model outputs [[...]]
            if len(obj) == 1 and isinstance(obj[0], list):
                obj = obj[0]
            
            tool_log = [x for x in obj if isinstance(x, dict)]
            if len(tool_log) != len(obj):
                non_dict_count = len(obj) - len(tool_log)
                warnings.append(f"Some tool_log items ({non_dict_count}) were not JSON objects")
            return tool_log, warnings
        else:
            warnings.append("tool_log must be a JSON array")
            return [], warnings
    except Exception as e:
        warnings.append(f"Failed to parse tool_log JSON: {e}")
        return [], warnings



# ============================================================================
# Main Rollout Function
# ============================================================================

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
    # Default-set tools are already documented in the system prompt; only
    # specialized tools' XML usage docs need to be appended on first activation.
    already_documented_tools: set[str] = set(DEFAULT_TOOL_NAMES)

    prompt = (task_cfg.get("input") or {}).get("prompt", "")

    # Build initial user message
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

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(len(orig_copies))},
        {"role": "user", "content": user_content},
    ]

    conversation_history: List[Dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(len(orig_copies))},
        {"role": "user", "content": history_text},
    ]

    tool_use_list: List[Dict[str, Any]] = []
    usage = {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    tool_calls_total = 0
    final_answer = ""
    all_warnings: List[str] = []
    behavior_flags: Dict[str, Any] = {
        "answered_before_first_tool": False,
        "had_unclosed_think": False,
    }
    force_final_answer_mode = False

    def _request_final_answer(reason: str) -> None:
        nonlocal force_final_answer_mode
        force_final_answer_mode = True
        prompt_text = (
            f"{reason} Please provide your final answer now with NO additional tool calls "
            f"and NO <tool_log> block. Use EXACT format: <answer>YOUR_FINAL_ANSWER</answer>."
        )
        messages.append({"role": "user", "content": prompt_text})
        conversation_history.append({"role": "user", "content": f"[System request] {prompt_text}"})

    for turn in range(max_rounds):
        # Call DeepEyes model
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=4000,
        )
        usage["api_calls"] += 1

        msg = resp.choices[0].message
        raw_content = msg.content or ""
        raw_content, normalize_warnings, normalize_flags = normalize_model_output_text(raw_content)
        all_warnings.extend([f"[turn {turn}] {w}" for w in normalize_warnings])
        if normalize_flags.get("had_unclosed_think"):
            behavior_flags["had_unclosed_think"] = True

        # Save raw output
        (run_dir / f"raw_model_output_turn_{turn}.txt").write_text(raw_content, encoding="utf-8")

        # Parse tool_log from XML
        tool_log, parse_warnings = parse_tool_log(raw_content)
        all_warnings.extend([f"[turn {turn}] {w}" for w in parse_warnings])
        if force_final_answer_mode:
            tool_log = []

        # Force tool usage on first turn
        if turn == 0 and not tool_log:
            if _has_direct_answer_attempt(raw_content):
                behavior_flags["answered_before_first_tool"] = True
                all_warnings.append(
                    f"[turn {turn}] Model attempted to answer before using any tools."
                )
            all_warnings.append(f"[turn {turn}] Model did not use tools in first turn, prompting to use tools...")
            messages.append({
                "role": "user",
                "content": "You MUST use image tools to analyze the image. Do NOT provide an answer without using tools first. Please output a <tool_log> block with your image tool calls now."
            })
            conversation_history.append({
                "role": "user",
                "content": "[System reminder: Please use tools first - output <tool_log> block]"
            })
            continue  # Retry this turn

        # Process tool calls
        if tool_log:
            messages.append({"role": "assistant", "content": raw_content})
            if raw_content:
                conversation_history.append({"role": "assistant", "content": raw_content})

            hit_tool_budget_this_turn = False
            for tool_entry in tool_log:
                name = tool_entry.get("tool_name", "")
                args = tool_entry.get("arguments", {})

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
                    error_text = f"Tool {name} skipped: {json.dumps(error_out, ensure_ascii=False)}"
                    messages.append({"role": "user", "content": error_text})
                    conversation_history.append({
                        "role": "tool_response",
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    conversation_history.append({"role": "user", "content": error_text})
                    all_warnings.append(f"Exceeded max_tool_calls={max_tool_calls}")
                    hit_tool_budget_this_turn = True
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
                    user_text, short_log, newly_documented = build_xml_search_response(
                        args.get("query", ""), search_out, already_documented_tools
                    )
                    already_documented_tools.update(newly_documented)
                    messages.append({"role": "user", "content": user_text})
                    conversation_history.append({
                        "role": "tool_response",
                        "content": short_log,
                    })
                    continue

                # Execute tool
                if name not in IMAGE_TOOLS:
                    error_out = {"ok": "false", "error": f"Unknown atomic image tool: {name}"}
                    error_text = f"Tool {name} error: {json.dumps(error_out, ensure_ascii=False)}"
                    messages.append({"role": "user", "content": error_text})
                    conversation_history.append({
                        "role": "tool_response",
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    conversation_history.append({"role": "user", "content": error_text})
                    all_warnings.append(f"Unknown tool {name}")
                    continue

                if name not in active_tool_names:
                    error_out = {
                        "ok": "false",
                        "error": f"Atomic image tool '{name}' is not active. Call tool_search first and use a returned tool.",
                    }
                    error_text = f"Tool {name} error: {json.dumps(error_out, ensure_ascii=False)}"
                    messages.append({"role": "user", "content": error_text})
                    conversation_history.append({
                        "role": "tool_response",
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    conversation_history.append({"role": "user", "content": error_text})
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

                    out_path_str = out.get("output_path")
                    if out_path_str:
                        new_index = out["new_image_index"]
                        out_path = Path(out_path_str)
                        label = out.get("label", "")
                        img_info = f"[Image {new_index}: {name}"
                        if label:
                            img_info += f" - {label}"
                        img_info += "]"

                        img_count = sum(1 for m in messages if isinstance(m.get("content"), list)
                                       and any(c.get("type") == "image_url" for c in m["content"] if isinstance(c, dict)))
                        image_params = get_native_image_params(img_count)
                        # 统一图像策略：用 CLI 参数覆盖 native 默认值，确保各类模型收到一致图像
                        image_params["max_pixels"] = max_image_pixels
                        image_params["quality"] = image_quality
                        image_params["max_size_mb"] = image_max_size_mb

                        messages.append({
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

                        conversation_history.append({
                            "role": "tool_response",
                            "content": json.dumps(out, ensure_ascii=False),
                        })
                        conversation_history.append({
                            "role": "user",
                            "content": f"{img_info} - {out_path.name}",
                        })
                    else:
                        # Text-only tools (e.g., get_image_size) do not produce a new image.
                        result_text = f"Tool {name} result: {json.dumps(out, ensure_ascii=False)}"
                        messages.append({"role": "user", "content": result_text})
                        conversation_history.append({
                            "role": "tool_response",
                            "content": json.dumps(out, ensure_ascii=False),
                        })
                        conversation_history.append({"role": "user", "content": result_text})

                except Exception as e:
                    error_out = {"ok": "false", "error": str(e)}
                    if isinstance(e, MultiToolInputError):
                        error_out["image_sizes"] = e.image_sizes
                    error_text = f"Tool {name} error: {json.dumps(error_out, ensure_ascii=False)}"
                    messages.append({"role": "user", "content": error_text})
                    conversation_history.append({
                        "role": "tool_response",
                        "content": json.dumps(error_out, ensure_ascii=False),
                    })
                    conversation_history.append({"role": "user", "content": error_text})
                    all_warnings.append(f"Tool {name} error: {e}")

            if hit_tool_budget_this_turn:
                if turn < max_rounds - 1:
                    _request_final_answer(
                        f"Tool-call budget has been exhausted ({max_tool_calls})."
                    )
                    continue
                break

            if turn >= max_rounds - 2 and turn < max_rounds - 1:
                _request_final_answer("Only one model round remains.")
                continue

            continue  # Next turn

        # No tool calls - final answer
        messages.append({"role": "assistant", "content": raw_content})
        conversation_history.append({"role": "assistant", "content": raw_content})
        final_answer = _extract_answer_text(raw_content)
        if not final_answer and turn < max_rounds - 1:
            all_warnings.append(f"[turn {turn}] Assistant response contained no extractable final answer")
            _request_final_answer("Your previous response did not contain a final answer.")
            continue
        break

    # Request final answer if exhausted rounds
    if not final_answer and turn == max_rounds - 1:
        _request_final_answer("Reasoning rounds have been exhausted.")

        try:
            final_resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=4000,
            )
            usage["api_calls"] += 1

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

    # Save conversation history
    # Build tools schema for conversation record (same format as OpenAI)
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
        "driver": "deepeyes",
        "model": model,
        "temperature": temperature,
        "usage": usage,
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



# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_json", type=str, default="")
    ap.add_argument("--task_dir", type=str, default="")
    ap.add_argument("--dataset_root", type=str, default="")
    ap.add_argument("--images_dir", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="", help="Output directory. Default: runs/atomic/deepeyes")
    ap.add_argument("--model_path", type=str, required=True, help="Path to DeepEyes model")
    ap.add_argument("--temperature", type=float, default=0.0)
    
    # Multi-turn settings
    ap.add_argument("--max_rounds", type=int, default=30, help="Max model turns")
    ap.add_argument("--max_tool_calls", type=int, default=30, help="Max total tool calls")
    
    # Rate limiting
    ap.add_argument("--task_delay", type=float, default=0.0, help="Delay between tasks (seconds)")

    # Image settings
    ap.add_argument("--max_image_pixels", type=int, default=8192*8192)
    ap.add_argument("--image_quality", type=int, default=95)
    ap.add_argument("--image_max_size_mb", type=float, default=3.5)
    
    # Skip and shard options
    ap.add_argument("--skip_existing", action="store_true", help="Skip tasks that already have run_meta.json")
    ap.add_argument("--shard", type=int, default=0, help="Shard index (0-based)")
    ap.add_argument("--num_shards", type=int, default=1, help="Total number of shards")
    ap.add_argument("--max_tasks", type=int, default=0, help="Max tasks to process (0 = unlimited)")

    args = ap.parse_args()

    # Create DeepEyes client
    client = make_deepeyes_client(args.model_path)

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
    
    # Auto-generate out_dir
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = Path("runs/atomic/deepeyes")

    # Apply sharding
    if args.num_shards > 1:
        total = len(tasks)
        shard_size = (total + args.num_shards - 1) // args.num_shards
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
        
        # Skip if already completed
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
                print(f"[RETRY] {t.name} (incomplete run, retrying)")
        
        try:
            ds = resolve_dataset_root(t, dataset_root)
            
            m = run_one(
                client=client,
                task_json=t,
                dataset_root=ds,
                images_dir=images_dir,
                out_dir=out_dir,
                model=args.model_path,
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
# image-index-migration: applied (v1->1-based)
