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
    build_atomic_tools_schema,
    execute_tool_call,
    get_image_tool_names,
)
from common_utils import ensure_dir, read_json, write_json, image_to_data_url, utc_ts, get_native_image_params
from dataset_utils import resolve_dataset_root, resolve_image_path

IMAGE_TOOLS = set(get_image_tool_names())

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

DEEPEYES_SYSTEM_PROMPT_TEMPLATE = r'''You are a multimodal reasoning agent that solves visual questions step by step.

You have access to:
1. **Single Image tools** (via XML tool_log): colorspace_gray, colorspace_hsv, colorspace_lab, resize, rotate, translate, flip, blur, threshold, morphology, gradients, canny, pyramid, contours, draw_line, contour_area, arc_length, approx_poly, histogram, dft, template_match, hough_lines, hough_circles, watershed, distance_transform, peak_local_max, grabcut, features, denoise, inpaint, inrange_color, crop, zoom_in, floodfill, connected_components_with_stats, convertscaleabs, draw_circle, draw_grid, autocontrast, sharpen, invert, get_image_size
2. **Multi Image tools** (via XML tool_log): multi_arithmetic, multi_absdiff, multi_reduce, multi_bitwise, multi_copyto, multi_addweighted, multi_blendlinear, multi_seamless_clone, multi_concat, multi_find_homography, multi_estimate_affine, multi_ecc_align, multi_phase_correlate, multi_stitcher, multi_optical_flow, multi_background_subtraction, multi_template_match, multi_feature_describe, multi_descriptor_match, multi_stereo_disparity

## Image Management

- Original input images use the indices shown in the user message.
- Image 1 - {last_original_image_index} = original input image
- Image {first_generated_image_index}, {second_generated_image_index}, {third_generated_image_index} ... = processed images (created by tools)
- Each tool creates a NEW image with the next available index.
- Generated images are saved as transformed_image_<image_index>.png
- After each tool, you'll see: "[Image N: crop - description]"

## Workflow (ReAct Pattern)

For each step:
1. **Think**: What do I need to do?
2. **Act**: Use tools
3. **Observe**: Look at the results
4. **Repeat** until you have the answer
5. **Answer**: Give your final answer

## Response Format (Use XML blocks)

Use <think></think> for tool calls:
<think>
Your reasoning. What do you see? What do you need to do next?
</think>

Use <tool_log></tool_log> for tool calls:
<tool_log>
[
  {{"tool_name": "get_image_size", "arguments": {{"image_index": 1, "param": {{}}, "label": "Probe original image dimensions."}}}},
  {{"tool_name": "crop", "arguments": {{"image_index": 1, "param": {{"x1": 214, "y1": 87, "x2": 902, "y2": 615}}, "label": "Crop the central-left region of interest."}}}}
]
</tool_log>

Use <answer></answer> only when you are done:
<answer>
Your final answer.
</answer>

(**If you use <tool_log>, do NOT include <answer> in the same response.**)

## Image Tools - Simple Examples

**colorspace_gray** - Converts the image to a different color space (grayscale, HSV, or LAB). Useful for enhancing contrast or isolating specific color channels.
```
<tool_log>
[{{"tool_name": "colorspace_gray", "arguments": {{"image_index": 1, "param": {{}}, "label": "Convert the image to grayscale for structure analysis."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): No operation-specific fields.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**colorspace_hsv** - Converts the image to HSV and returns the HSV array as a 3-channel image through the existing save/visualization path.
```
<tool_log>
[{{"tool_name": "colorspace_hsv", "arguments": {{"image_index": 1, "param": {{}}, "label": "Convert the image to HSV for color-range inspection."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): No operation-specific fields.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**colorspace_lab** - Converts the image to LAB and returns the LAB array as a 3-channel image through the existing save/visualization path.
```
<tool_log>
[{{"tool_name": "colorspace_lab", "arguments": {{"image_index": 1, "param": {{}}, "label": "Convert the image to LAB for luminance-aware analysis."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): No operation-specific fields.
- `label` (`string`, optional): Optional description for why this tool call is being made.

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

**translate** - Shifts the image by a specified number of pixels in the specified direction (left, right, up, or down). You can specify any positive integer distance (recommended range: 1-10000 pixels). Default distance is 32 pixels. Returns translation details including direction, distance, and translation vector.
```
<tool_log>
[{{"tool_name": "translate", "arguments": {{"image_index": 1, "param": {{"direction": "right", "distance": 32}}, "label": "Shift the image content to the right."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.direction` (`string`, optional): Direction to shift image content: 'left', 'right', 'up', or 'down'. Newly exposed pixels are filled by OpenCV border behavior.
- `param.distance` (`integer`, optional): Number of pixels to move the image content in the selected direction. Default: 32; larger values reveal more border area.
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

**blur** - Applies blurring to reduce noise or smooth the image. Supports multiple blur methods: average (simple box blur), gaussian (weighted blur), median (good for salt-pepper noise), and bilateral (edge-preserving). Returns blur method and parameter details.
```
<tool_log>
[{{"tool_name": "blur", "arguments": {{"image_index": 1, "param": {{"method": "gaussian", "ksize": 5, "sigma_x": 0}}, "label": "Apply a light Gaussian blur to reduce noise."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.method` (`string`, required): Blur method: 'average'/'avg' (simple box blur), 'gaussian' (weighted blur, default), 'median' (good for salt-pepper noise), 'bilateral' (edge-preserving). Model can decide the value.
- `param.ksize` (`integer`, required): Kernel size (must be odd, 3-51). Used for average, gaussian, and median blur. Default: 5
- `param.sigma_x` (`number`, optional): Gaussian kernel standard deviation in X direction (0-10). Only for gaussian blur. Default: 0 (auto-calculated from ksize)
- `param.sigma_y` (`number`, optional): Gaussian kernel standard deviation in Y direction (0-10). Only for gaussian blur. Default: 0 (auto-calculated from ksize)
- `param.d` (`integer`, optional): Diameter of pixel neighborhood (1-50). Only for bilateral filter. Default: 9
- `param.sigma_color` (`number`, optional): Filter sigma in color space (1-200). Only for bilateral filter. Default: 75
- `param.sigma_space` (`number`, optional): Filter sigma in coordinate space (1-200). Only for bilateral filter. Default: 75
- `label` (`string`, optional): Optional description for why this tool call is being made.

**threshold** - Applies thresholding to create a binary image. Supports multiple color modes (grayscale or BGR channel-wise) and various threshold methods.
```
<tool_log>
[{{"tool_name": "threshold", "arguments": {{"image_index": 1, "param": {{"mode": "otsu", "invert": false, "color_mode": "grayscale"}}, "label": "Create an Otsu binary mask."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, required): Thresholding algorithm. 'otsu' chooses a global threshold automatically; 'binary' and 'binary_inv' use threshold_value; 'adaptive_mean'/'adaptive_gaussian' handle uneven lighting; 'trunc' and 'tozero' preserve partial intensity information.
- `param.invert` (`boolean`, optional): Invert the thresholded result after processing. Default: false; set true when foreground/background polarity is reversed.
- `param.color_mode` (`string`, optional): Color processing mode. 'grayscale' thresholds luminance as one channel; 'bgr' thresholds selected BGR channels independently. Default: 'grayscale'.
- `param.threshold_value` (`integer`, optional): Manual cutoff intensity for binary, binary_inv, trunc, and tozero modes. Pixels are compared against this 0-255 value; default: 127.
- `param.adaptive_block_size` (`integer`, optional): Odd local neighborhood size for adaptive thresholding. Larger values smooth over broader illumination changes; default: 11, range: 3-101.
- `param.adaptive_constant` (`integer`, optional): Constant subtracted from the adaptive local mean/weighted mean. Larger values make fewer pixels turn white; default: 2.
- `param.channels` (`array[integer]`, optional): BGR channel indices to process when color_mode='bgr': 0=blue, 1=green, 2=red. Default: [0, 1, 2].
- `label` (`string`, optional): Optional description for why this tool call is being made.

**morphology** - Applies morphological operations (erode, dilate, open, close) with flexible kernel size and shape.
```
<tool_log>
[{{"tool_name": "morphology", "arguments": {{"image_index": 1, "param": {{"op": "open", "kernel_size": 3, "iterations": 1, "kernel_shape": "rect"}}, "label": "Remove small bright noise with opening."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.op` (`string`, optional): Morphological operation. 'erode' shrinks bright regions, 'dilate' expands them, 'open' removes small bright noise, and 'close' fills small dark gaps. Default: 'open'.
- `param.kernel_size` (`integer`, optional): Size of the structuring element. Larger kernels make the operation stronger; even values are rounded up to odd. Default: 3, range: 3-21.
- `param.iterations` (`integer`, optional): Number of times to repeat the morphology operation. More iterations increase the effect; default: 1, range: 1-10.
- `param.kernel_shape` (`string`, optional): Structuring element shape. 'rect' affects square neighborhoods; 'ellipse' is gentler on rounded objects. Default: 'rect'.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**gradients** - Computes gradient images using Sobel (x or y direction) or Laplacian operator.
```
<tool_log>
[{{"tool_name": "gradients", "arguments": {{"image_index": 1, "param": {{"mode": "sobel_x"}}, "label": "Highlight vertical edge structure."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, required): Gradient operator to visualize edges: 'sobel_x' emphasizes vertical edges, 'sobel_y' emphasizes horizontal edges, and 'laplacian' emphasizes edges in all directions.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**canny** - Detects edges using Canny edge detector. Supports preset thresholds or custom values, and can deal with grayscale or individual BGR channels.
```
<tool_log>
[{{"tool_name": "canny", "arguments": {{"image_index": 1, "param": {{"preset": "medium", "color_mode": "grayscale"}}, "label": "Detect edges with the medium Canny preset."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.preset` (`string`, optional): Preset Canny sensitivity. 'low' detects more weak edges, 'high' keeps only stronger edges, and 'medium' is the default. Custom threshold_low and threshold_high override this.
- `param.threshold_low` (`integer`, optional): Lower Canny hysteresis threshold. Smaller values include weaker/fainter edges; used only when threshold_high is also provided. Range: 0-255.
- `param.threshold_high` (`integer`, optional): Upper Canny hysteresis threshold. Larger values require stronger edges; used only when threshold_low is also provided. Range: 0-255.
- `param.color_mode` (`string`, optional): Edge detection mode. 'grayscale' detects luminance edges; 'bgr' detects edges on selected color channels separately. Default: 'grayscale'.
- `param.channels` (`array[integer]`, optional): BGR channel indices to process when color_mode='bgr': 0=blue, 1=green, 2=red. Default: [0, 1, 2].
- `label` (`string`, optional): Optional description for why this tool call is being made.

**pyramid** - Applies image pyramid operations (upsample or downsample by one level). Returns size information.
```
<tool_log>
[{{"tool_name": "pyramid", "arguments": {{"image_index": 1, "param": {{"mode": "pyr_down"}}, "label": "Downsample one pyramid level."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, optional): Pyramid operation. 'pyr_down' downsamples by one level after smoothing; 'pyr_up' upsamples by one level. Useful for changing scale before visual inspection.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**contours** - Finds contours using Canny edges and returns bounding boxes/areas. Helpful for locating shapes before further analysis.
```
<tool_log>
[{{"tool_name": "contours", "arguments": {{"image_index": 1, "param": {{"mode": "external", "canny_low": 100, "canny_high": 200, "max_contours": 20}}, "label": "Find outer contours in the edge map."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.mode` (`string`, optional): Contour retrieval mode. 'external' returns only outer contours; 'list' also returns nested/internal contours. Default: 'external'.
- `param.canny_low` (`integer`, optional): Lower Canny threshold used to create the edge map before finding contours. Lower values detect weaker edges and may create more contours. Default: 100.
- `param.canny_high` (`integer`, optional): Upper Canny threshold used to create the edge map before finding contours. Higher values keep only stronger edges and may reduce contours. Default: 200.
- `param.rank` (`integer`, optional): Optional area rank of a single contour to return after sorting by area in descending order. Use 1 for the largest contour.
- `param.max_contours` (`integer`, optional): Maximum number of largest contours to include when rank is not set. Use 0 or a negative value to keep all. Default: 20.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**draw_line** - Draws a line segment between two points with configurable color and thickness.
```
<tool_log>
[{{"tool_name": "draw_line", "arguments": {{"image_index": 1, "param": {{"x1": 50, "y1": 50, "x2": 400, "y2": 50, "color": [0, 255, 0], "thickness": 2}}, "label": "Draw a green reference line."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.x1` (`integer`, required): X coordinate of the line start point in pixels, measured from the left edge.
- `param.y1` (`integer`, required): Y coordinate of the line start point in pixels, measured from the top edge.
- `param.x2` (`integer`, required): X coordinate of the line end point in pixels, measured from the left edge.
- `param.y2` (`integer`, required): Y coordinate of the line end point in pixels, measured from the top edge.
- `param.color` (`array[integer]`, optional): Line color as [B, G, R] channel values in 0-255. Default: [0, 255, 0] (green).
- `param.thickness` (`integer`, optional): Line thickness in pixels. Values below 1 are clamped to 1; default: 2.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**contour_area** - Calculates contour areas using cv2.contourArea and overlays the values near each contour. Useful for comparing object sizes.
```
<tool_log>
[{{"tool_name": "contour_area", "arguments": {{"image_index": 1, "param": {{"mode": "external", "canny_low": 100, "canny_high": 200, "max_contours": 10, "color": [255, 0, 0], "thickness": 2}}, "label": "Measure and annotate the largest contour areas."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, optional): Contour retrieval mode. 'external' measures only outer contours; 'list' also measures nested/internal contours. Default: 'external'.
- `param.canny_low` (`integer`, optional): Lower Canny threshold used before contour extraction. Lower values include weaker edges and can increase measured contours. Default: 100.
- `param.canny_high` (`integer`, optional): Upper Canny threshold used before contour extraction. Higher values require stronger edges and can reduce measured contours. Default: 200.
- `param.rank` (`integer`, optional): Optional area rank of the contour to measure after sorting largest to smallest. Use 1 for the largest contour.
- `param.max_contours` (`integer`, optional): Maximum number of largest contours to measure when rank is not set. Default: 20.
- `param.color` (`array[integer]`, optional): Overlay color for measured contours and text as [B, G, R]. Default: [255, 0, 0] (blue).
- `param.thickness` (`integer`, optional): Contour outline thickness in pixels for the overlay. Values below 1 are clamped to 1; default: 2.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**arc_length** - Computes contour perimeters using cv2.arcLength and overlays the values. Helps measure object outlines.
```
<tool_log>
[{{"tool_name": "arc_length", "arguments": {{"image_index": 1, "param": {{"mode": "external", "canny_low": 100, "canny_high": 200, "max_contours": 10, "color": [0, 0, 255], "thickness": 2}}, "label": "Measure and annotate contour perimeters."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, optional): Contour retrieval mode. 'external' measures only outer contours; 'list' also measures nested/internal contours. Default: 'external'.
- `param.canny_low` (`integer`, optional): Lower Canny threshold used before contour extraction. Lower values include weaker edges and can increase measured contours. Default: 100.
- `param.canny_high` (`integer`, optional): Upper Canny threshold used before contour extraction. Higher values require stronger edges and can reduce measured contours. Default: 200.
- `param.rank` (`integer`, optional): Optional area rank of the contour to measure after sorting largest to smallest. Use 1 for the largest contour.
- `param.max_contours` (`integer`, optional): Maximum number of largest contours to measure when rank is not set. Default: 20.
- `param.color` (`array[integer]`, optional): Overlay color for measured contours and text as [B, G, R]. Default: [0, 0, 255] (red).
- `param.thickness` (`integer`, optional): Contour outline thickness in pixels for the overlay. Values below 1 are clamped to 1; default: 2.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**approx_poly** - Approximates contours with fewer points using cv2.approxPolyDP (epsilon_ratio controls simplification). Great for polygonal shape summaries.
```
<tool_log>
[{{"tool_name": "approx_poly", "arguments": {{"image_index": 1, "param": {{"mode": "external", "canny_low": 100, "canny_high": 200, "epsilon_ratio": 0.02, "max_contours": 10, "color": [255, 0, 255], "thickness": 2}}, "label": "Approximate contours as polygons."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, optional): Contour retrieval mode. 'external' simplifies only outer contours; 'list' also includes nested/internal contours. Default: 'external'.
- `param.canny_low` (`integer`, optional): Lower Canny threshold used before contour extraction. Lower values include weaker edges and can increase polygons. Default: 100.
- `param.canny_high` (`integer`, optional): Upper Canny threshold used before contour extraction. Higher values require stronger edges and can reduce polygons. Default: 200.
- `param.rank` (`integer`, optional): Optional area rank of the contour to simplify after sorting largest to smallest. Use 1 for the largest contour.
- `param.max_contours` (`integer`, optional): Maximum number of largest contours to simplify when rank is not set. Default: 20.
- `param.epsilon_ratio` (`number`, optional): Simplification tolerance as a fraction of contour perimeter. Larger values produce fewer polygon vertices; default: 0.02.
- `param.color` (`array[integer]`, optional): Overlay color for approximated polygons and point-count labels as [B, G, R]. Default: [255, 0, 255] (magenta).
- `param.thickness` (`integer`, optional): Polygon outline thickness in pixels for the overlay. Values below 1 are clamped to 1; default: 2.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**histogram** - Applies histogram equalization or CLAHE to enhance image contrast. Supports multiple color modes (grayscale, BGR, HSV) and flexible channel selection to preserve color information or deal with specific channels.
```
<tool_log>
[{{"tool_name": "histogram", "arguments": {{"image_index": 1, "param": {{"mode": "clahe", "color_mode": "grayscale", "clip_limit": 2.0, "tile_grid_size": [8, 8]}}, "label": "Enhance local contrast with CLAHE."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, optional): Contrast enhancement method. 'equalize' applies global histogram equalization; 'clahe' applies local adaptive equalization to avoid over-amplifying the whole image.
- `param.color_mode` (`string`, optional): Color space used for equalization. 'grayscale' processes luminance only; 'bgr' can process selected channels; 'hsv' always enhances the V/value channel. Default: 'grayscale'.
- `param.channels` (`array[integer]`, optional): BGR channel indices to equalize when color_mode is 'bgr': 0=blue, 1=green, 2=red. Ignored for HSV, which always enhances V/value only. Default for BGR: [0, 1, 2].
- `param.clip_limit` (`number`, optional): CLAHE contrast limiting threshold. Higher values increase local contrast but may amplify noise. Default: 2.0.
- `param.tile_grid_size` (`array[integer]`, optional): CLAHE tile grid as [columns, rows]. Smaller tiles enhance more local contrast; larger tiles behave closer to global equalization. Default: [8, 8].
- `label` (`string`, optional): Optional description for why this tool call is being made.

**dft** - Computes and visualizes the Discrete Fourier Transform magnitude spectrum.
```
<tool_log>
[{{"tool_name": "dft", "arguments": {{"image_index": 1, "param": {{}}, "label": "Visualize the Fourier magnitude spectrum."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): No operation-specific fields.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**template_match** - Matches a template image within the source image. Returns match score and bounding box coordinates.
```
<tool_log>
[{{"tool_name": "template_match", "arguments": {{"image_index": 1, "param": {{"template_image_index": 2, "method": "ccorr"}}, "label": "Find the template image inside the source image."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- Required combination for `param`: provide `param.template_path`, or `param.template_image_index`.
- `param.template_path` (`string`, conditionally required): Local filesystem path to the template image to search for. Use template_image_index instead when the template already exists in the current image state.
- `param.method` (`string`, optional): Template matching score method. Default: 'ccorr'. 'ccorr' uses normalized correlation, 'ccoeff' uses normalized correlation coefficient, and 'sqdiff' treats lower scores as better matches.
- `param.template_image_index` (`integer`, conditionally required): Optional image index for the template image in the current state. If provided, it is resolved to template_path automatically.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**hough_lines** - Detects line segments in the image using Hough transform. Returns line coordinates and lengths. By default uses stricter parameters to reduce false positives. You can adjust threshold (higher = stricter, fewer lines) and minLineLength (higher = longer lines only) to control detection sensitivity.
```
<tool_log>
[{{"tool_name": "hough_lines", "arguments": {{"image_index": 1, "param": {{"threshold": 80, "minLineLength": 50, "maxLineGap": 10, "canny_low": 80, "canny_high": 200, "max_lines": 20}}, "label": "Detect prominent line segments."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.threshold` (`integer`, optional): Hough accumulator vote threshold. Higher values require stronger line evidence and return fewer segments. Default: 80.
- `param.minLineLength` (`integer`, optional): Minimum accepted line segment length in pixels. Increase to ignore short fragments; default: 50.
- `param.maxLineGap` (`integer`, optional): Maximum gap in pixels that can be bridged between collinear edge segments. Larger values merge broken lines; default: 10.
- `param.canny_low` (`integer`, optional): Lower Canny threshold for the edge map passed to HoughLinesP. Lower values include weaker edges and may create more line candidates. Default: 80.
- `param.canny_high` (`integer`, optional): Upper Canny threshold for the edge map passed to HoughLinesP. Higher values require stronger edges and may reduce line candidates. Default: 200.
- `param.max_lines` (`integer`, optional): Maximum number of longest detected line segments to return in metadata. Use 0 or a negative value to keep all. Default: 20.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**hough_circles** - Detects circles in the image using Hough transform. Returns circle centers and radii. By default uses stricter parameters to reduce false positives. You can adjust param2 (higher = stricter, fewer circles) and minDist (higher = circles must be farther apart) to control detection sensitivity.
```
<tool_log>
[{{"tool_name": "hough_circles", "arguments": {{"image_index": 1, "param": {{"dp": 1.2, "minDist": 50, "param1": 100, "param2": 50, "minRadius": 10, "maxRadius": 0, "max_circles": 20}}, "label": "Detect circular objects."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.dp` (`number`, optional): Inverse ratio of accumulator resolution to image resolution for HoughCircles. Larger values use a coarser accumulator and may miss precise centers. Default: 1.2.
- `param.minDist` (`integer`, optional): Minimum distance in pixels between detected circle centers. Increase to suppress duplicate nearby circles; default: 50.
- `param.param1` (`integer`, optional): Upper Canny edge threshold used internally by HoughCircles. Higher values keep only stronger circle edges. Default: 100.
- `param.param2` (`integer`, optional): Accumulator threshold for circle center detection. Higher values are stricter and return fewer circles; default: 50.
- `param.minRadius` (`integer`, optional): Minimum circle radius in pixels to detect. Increase to ignore small circular noise; default: 10.
- `param.maxRadius` (`integer`, optional): Maximum circle radius in pixels to detect. Use 0 for no upper radius limit; default: 0.
- `param.max_circles` (`integer`, optional): Maximum number of largest-radius detected circles to return in metadata. Default: 20.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**watershed** - Applies marker-based watershed segmentation. If `markers_image_index` is provided, the dispatcher resolves it to the sibling sidecar `<basename>.markers.png` (16-bit single-channel, produced by peak_local_max) and runs cv2.watershed; only `num_regions` is reported. If `markers_image_index` is omitted, falls back to the legacy auto-marker pipeline (Otsu + distance-transform + ratio threshold) controlled by `max_regions`.
```
<tool_log>
[{{"tool_name": "watershed", "arguments": {{"image_index": 1, "param": {{"markers_image_index": 3}}, "label": "Split touching objects using peak_local_max seeds."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the topology source image (8-bit BGR). Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.markers_image_index` (`integer`, optional): Optional 1-based index of a peak_local_max visualization. The dispatcher looks for the sibling sidecar <basename>.markers.png (16U single-channel) and raises if it is missing. When omitted, the legacy auto-marker pipeline runs.
- `param.max_regions` (`integer`, optional): Maximum number of watershed region labels to include in returned metadata (legacy auto-marker path only). Default: 20; the visualization still marks all detected boundaries.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**distance_transform** - Computes the per-pixel distance from each foreground pixel to the nearest background pixel (cv2.distanceTransform). Input must be a binary foreground mask (or near-binary); output is an 8-bit normalized grayscale visualization where brighter = farther from boundary. Intended to feed peak_local_max + watershed for splitting touching round objects.
```
<tool_log>
[{{"tool_name": "distance_transform", "arguments": {{"image_index": 1, "param": {{"distance_type": "l2", "mask_size": 5, "mask_threshold": 0}}, "label": "Build a distance field from the binary foreground mask."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the binary foreground mask to operate on. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mask_threshold` (`integer`, optional): Pixels > this threshold are treated as foreground. Default: 0 (use any non-zero pixel).
- `param.distance_type` (`string`, optional): Distance metric: 'l2' (Euclidean, default), 'l1' (cityblock), or 'c' (Chebyshev).
- `param.mask_size` (`integer`, optional): OpenCV mask sizes: 0, 3, or 5. Current build accepts all three for L1/L2/C; L2+5 is recommended.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**peak_local_max** - Finds local maxima in a single-channel scalar field (typically the 8U distance-transform visualization) and emits cv2.watershed-compatible seed markers. Main output is an 8-bit BGR visualization (red dots at peaks + 'peaks=N' text) for VLM inspection; the integer-valued markers are written to a 16-bit single-channel sidecar PNG <basename>.markers.png and consumed by watershed via markers_image_index.
```
<tool_log>
[{{"tool_name": "peak_local_max", "arguments": {{"image_index": 2, "param": {{"mask_image_index": 1, "min_distance": 5, "threshold_rel": 0.4, "exclude_border": 1}}, "label": "Find one seed per object from the distance field."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the distance-transform visualization to scan for peaks. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mask_image_index` (`integer`, required): Required 1-based index pointing to the binary foreground mask (e.g. the inrange_color output). The dispatcher resolves it automatically; image_index should point to the distance_transform visualization of the same mask.
- `param.min_distance` (`integer`, optional): Minimum pixel separation between peaks (~ minimum object radius). Default: 5.
- `param.threshold_rel` (`number`, optional): Keep peaks where dist >= threshold_rel * max(dist). Default: 0.4. Distance is re-computed in float32 from the mask internally.
- `param.threshold_abs` (`number`, optional): Optional absolute distance cutoff. Coexists with threshold_rel: effective threshold = max(threshold_abs, threshold_rel * dist.max()).
- `param.exclude_border` (`integer`, optional): Drop peaks within this many pixels of the image border to suppress false maxima. Default: 0 (recommend >=1).
- `param.max_peaks` (`integer`, optional): Optional cap on returned peaks (sorted by distance value descending). Default: null (no cap).
- `label` (`string`, optional): Optional description for why this tool call is being made.

**grabcut** - Performs foreground/background segmentation using GrabCut algorithm with preset rectangle. Returns foreground pixel statistics.
```
<tool_log>
[{{"tool_name": "grabcut", "arguments": {{"image_index": 1, "param": {{"preset": "center"}}, "label": "Segment the central foreground object."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.preset` (`string`, optional): Initial GrabCut rectangle preset. 'tight' assumes the foreground is near the center and smaller; 'loose' includes more border context; 'center' is the default balanced crop.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**features** - Detects and draws keypoints using various feature detection methods (harris, shi_tomasi, sift, surf, fast, brief, orb). Returns keypoint coordinates.
```
<tool_log>
[{{"tool_name": "features", "arguments": {{"image_index": 1, "param": {{"method": "orb", "max_points": 50}}, "label": "Detect ORB keypoints."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.method` (`string`, optional): Feature detector to run. Corner detectors ('harris', 'shi_tomasi') suit geometric corners; SIFT/SURF/ORB/BRIEF are local keypoint descriptors; FAST is a fast corner detector.
- `param.max_points` (`integer`, optional): Maximum number of strongest keypoint coordinates to include in the text/metadata output. Default: 50.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**denoise** - Applies fast non-local means denoising. Supports grayscale, color, or per-channel.
```
<tool_log>
[{{"tool_name": "denoise", "arguments": {{"image_index": 1, "param": {{"mode": "fast_means_color", "h": 10, "h_color": 10, "template_window": 7, "search_window": 21}}, "label": "Denoise the image while preserving color details."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, optional): Denoising mode. 'fast_means_color' denoises color images jointly; 'fast_means_gray' converts to grayscale first; 'fast_means_bgr_channel' denoises selected BGR channels independently. Default: 'fast_means_color'.
- `param.h` (`number`, optional): Filter strength for luminance or grayscale denoising. Larger values remove more noise but can smooth details. Default: 10, range: 1-50.
- `param.h_color` (`number`, optional): Filter strength for color components in fast_means_color mode. Larger values smooth color noise more aggressively. Default: 10, range: 1-50.
- `param.template_window` (`integer`, optional): Odd patch size used to compare local neighborhoods. Larger windows are smoother but slower and may blur texture. Default: 7, range: 3-21.
- `param.search_window` (`integer`, optional): Odd search window size for similar patches. Larger windows can improve denoising at higher cost. Default: 21, range: 3-31.
- `param.channels` (`array[integer]`, optional): BGR channel indices to denoise when mode='fast_means_bgr_channel': 0=blue, 1=green, 2=red. Default: [0, 1, 2].
- `label` (`string`, optional): Optional description for why this tool call is being made.

**inpaint** - Inpaints (fills) regions in the image using automatically generated mask. Supports custom parameters for mask generation and inpainting method.
```
<tool_log>
[{{"tool_name": "inpaint", "arguments": {{"image_index": 1, "param": {{"preset": "canny", "canny_low": 100, "canny_high": 200, "radius": 3, "method": "telea"}}, "label": "Inpaint edge-like defects detected by Canny."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.preset` (`string`, optional): Mask generation strategy. 'canny' inpaints edge-like structures detected by Canny; 'threshold' inpaints bright regions selected by threshold_value. Default: 'canny'.
- `param.canny_low` (`integer`, optional): Lower Canny threshold used to build the inpaint mask when preset='canny'. Lower values mark more weak edges for filling. Default: 100, range: 0-255.
- `param.canny_high` (`integer`, optional): Upper Canny threshold used to build the inpaint mask when preset='canny'. Higher values keep only stronger edges in the mask. Default: 200, range: 0-255.
- `param.threshold_value` (`integer`, optional): Gray-level cutoff for building the inpaint mask when preset='threshold'. Pixels above this value are filled. Default: 127, range: 0-255.
- `param.radius` (`integer`, optional): Neighborhood radius in pixels used by the inpainting algorithm. Larger values blend over wider areas but can smear detail. Default: 3, range: 1-10.
- `param.method` (`string`, optional): Inpainting algorithm. 'telea' is fast and works well for small defects; 'ns' uses Navier-Stokes style propagation and may preserve linear structures differently. Default: 'telea'.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**inrange_color** - Creates a binary mask of pixels whose colors fall within a given range (HSV or BGR). Default returns the binary mask itself; pass output_format='masked_image' to instead get the original image with non-matching pixels zeroed out.
```
<tool_log>
[{{"tool_name": "inrange_color", "arguments": {{"image_index": 1, "param": {{"colorspace": "hsv", "lower": [0, 50, 50], "upper": [10, 255, 255], "output_format": "mask"}}, "label": "Mask red-hue pixels in HSV space."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.colorspace` (`string`, optional): Color space used for range masking. 'hsv' is usually easier for selecting hues under changing brightness; 'bgr' uses raw image channels. Default: 'hsv'.
- `param.lower` (`array[number]`, required): Required lower bound [h, s, v] for HSV or [b, g, r] for BGR. HSV uses H in 0-179 and S/V in 0-255; BGR channels use 0-255. Each lower value must be <= the corresponding upper value.
- `param.upper` (`array[number]`, required): Required upper bound [h, s, v] for HSV or [b, g, r] for BGR. HSV uses H in 0-179 and S/V in 0-255; BGR channels use 0-255. Each upper value must be >= the corresponding lower value.
- `param.output_format` (`string`, optional): 'mask' (default) returns the binary mask; 'masked_image' returns the original pixels inside the range on a black background. Other values raise ValueError.
- `label` (`string`, optional): Optional description for why this tool call is being made.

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

**floodfill** - Performs flood fill operation starting from a seed point. Fills connected pixels with similar color values. Useful for region segmentation and filling enclosed areas.
```
<tool_log>
[{{"tool_name": "floodfill", "arguments": {{"image_index": 1, "param": {{"x": 100, "y": 100, "loDiff": [10, 10, 10], "upDiff": [10, 10, 10], "newVal": [0, 255, 0]}}, "label": "Flood-fill the connected region from the seed point."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.x` (`integer`, required): X coordinate of the flood-fill seed pixel. The filled region grows from this point among similar neighboring pixels.
- `param.y` (`integer`, required): Y coordinate of the flood-fill seed pixel. The filled region grows from this point among similar neighboring pixels.
- `param.loDiff` (`array[integer]`, optional): Allowed negative color difference from the seed/reference pixel as [B, G, R]. Larger values make the fill include darker or lower-channel neighboring pixels. Default: [10, 10, 10].
- `param.upDiff` (`array[integer]`, optional): Allowed positive color difference from the seed/reference pixel as [B, G, R]. Larger values make the fill include brighter or higher-channel neighboring pixels. Default: [10, 10, 10].
- `param.newVal` (`array[integer]`, optional): Replacement color painted into the filled region as [B, G, R]. Default: [0, 255, 0] (green).
- `param.flags` (`integer`, optional): OpenCV floodFill flags controlling connectivity and comparison mode. Default uses 4-connected fixed-range filling.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**connected_components_with_stats** - Finds and analyzes connected components in a binary image. Returns statistics including bounding boxes, areas, and centroids for each component. Useful for object detection and region analysis.
```
<tool_log>
[{{"tool_name": "connected_components_with_stats", "arguments": {{"image_index": 1, "param": {{"threshold_mode": "otsu", "connectivity": 8, "max_components": 20}}, "label": "Find connected foreground components."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.threshold_mode` (`string`, optional): How to obtain the binary image before connected-components analysis. 'otsu' auto-thresholds, 'binary' uses threshold_value, and 'none' treats the current grayscale image as already binary.
- `param.threshold_value` (`integer`, optional): Manual cutoff intensity used when threshold_mode='binary'. Pixels above this value are foreground. Default: 127.
- `param.connectivity` (`integer`, optional): Pixel neighborhood used to join foreground regions. 4 connects only horizontal/vertical neighbors; 8 also connects diagonals. Default: 8.
- `param.max_components` (`integer`, optional): Maximum number of largest connected components to report in metadata. Default: 20.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**convertscaleabs** - Converts image to absolute value and scales it to 0-255 range. Useful for visualizing gradient images or other signed data. Applies scaling and offset transformations.
```
<tool_log>
[{{"tool_name": "convertscaleabs", "arguments": {{"image_index": 1, "param": {{"alpha": 1.2, "beta": 10}}, "label": "Increase contrast and brightness with linear scaling."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.alpha` (`number`, optional): Multiplicative scale factor applied before absolute conversion. Increase to amplify weak gradients or low-contrast values. Default: 1.0.
- `param.beta` (`number`, optional): Additive offset applied before absolute conversion. Use to brighten or shift values before clipping to 0-255. Default: 0.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**draw_circle** - Draws a circle on the image at specified center coordinates with given radius. Supports customizable color and thickness. Useful for marking circular regions or objects.
```
<tool_log>
[{{"tool_name": "draw_circle", "arguments": {{"image_index": 1, "param": {{"x": 250, "y": 250, "radius": 80, "color": [0, 255, 0], "thickness": 2}}, "label": "Mark a circular region of interest."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.x` (`integer`, required): X coordinate of the circle center in pixels, measured from the left edge.
- `param.y` (`integer`, required): Y coordinate of the circle center in pixels, measured from the top edge.
- `param.radius` (`integer`, required): Circle radius in pixels. Must be positive and should fit the region you want to mark.
- `param.color` (`array[integer]`, optional): Circle color as [B, G, R] channel values in 0-255. Default: [0, 255, 0] (green).
- `param.thickness` (`integer`, optional): Circle outline thickness in pixels. Use -1 to draw a filled circle; default: 2.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**draw_grid** - Overlays a regular grid on the image by splitting it into a specified number of rows and columns. Useful for spatial reasoning, region localization, coarse measurement, and visual reference.
```
<tool_log>
[{{"tool_name": "draw_grid", "arguments": {{"image_index": 1, "param": {{"rows": 3, "cols": 3, "color": [0, 255, 0], "thickness": 1, "show_border": true, "label_mode": "grid_index", "font_scale": 0.5}}, "label": "Overlay a 3 by 3 reference grid."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.rows` (`integer`, required): Number of row partitions. The image height is divided evenly into this many rows.
- `param.cols` (`integer`, required): Number of column partitions. The image width is divided evenly into this many columns.
- `param.color` (`array[integer]`, optional): Grid line and label color as [B, G, R] channel values in 0-255. Default: [0, 255, 0] (green).
- `param.thickness` (`integer`, optional): Grid line thickness in pixels. Larger values make cell boundaries easier to see on high-resolution images. Default: 1.
- `param.show_border` (`boolean`, optional): Whether to draw the outer image border together with internal grid lines, default true
- `param.label_mode` (`string`, optional): Optional grid labels. 'none' draws only lines; 'grid_index' labels cells as row/column; 'pixel' labels grid intersections with pixel coordinates. Default: 'none'.
- `param.font_scale` (`number`, optional): OpenCV font scale for grid labels when label_mode is enabled. Increase for large images or reduce when labels overlap. Default: 0.5.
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

**invert** - Inverts the image colors. Useful for polarity reversal, quick contrast inspection, and binary-style preprocessing.
```
<tool_log>
[{{"tool_name": "invert", "arguments": {{"image_index": 1, "param": {{}}, "label": "Invert image colors for polarity inspection."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): 1-based index of the image to operate on in the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): No operation-specific fields.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_arithmetic** - Applies pairwise pixel-wise arithmetic to two aligned images. Supports add, subtract, multiply, and divide.
```
<tool_log>
[{{"tool_name": "multi_arithmetic", "arguments": {{"image_a_index": 1, "image_b_index": 2, "param": {{"mode": "subtract", "scale": 1.0}}, "label": "Subtract the second aligned image from the first."}}}}]
</tool_log>
```
- `image_a_index` (`integer`, required): Index of the first input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `image_b_index` (`integer`, required): Index of the second input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `mask_image_index` (`integer`, optional): Optional mask image index restricting where the arithmetic operation is applied. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, required): Pixel-wise arithmetic operation: 'add' sums aligned pixels, 'subtract' highlights signed differences, 'multiply' emphasizes shared bright structure, and 'divide' visualizes relative ratios.
- `param.scale` (`number`, optional): Global multiplier applied to multiply/divide outputs. Increase to make weak results more visible; default: 1.0.
- `param.epsilon` (`number`, optional): Small constant added to the denominator in divide mode to avoid division by zero. Default: 1e-6.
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
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_reduce** - Aggregates multiple aligned images by reducing them pixel-wise. Supports mean, min, and max.
```
<tool_log>
[{{"tool_name": "multi_reduce", "arguments": {{"image_indices": [1, 2, 3], "param": {{"mode": "mean", "round_output": true}}, "label": "Average three aligned frames."}}}}]
</tool_log>
```
- `image_indices` (`array[integer]`, required): Ordered list of input image indices. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, required): Pixel-wise reduction across aligned images. 'mean' averages frames, 'min' keeps the darkest value, and 'max' keeps the brightest value.
- `param.round_output` (`boolean`, optional): Whether to round averaged values before clipping to uint8. Default: true.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_bitwise** - Applies pixel-wise logical operations to images or masks. Supports and, or, xor, and not.
```
<tool_log>
[{{"tool_name": "multi_bitwise", "arguments": {{"image_a_index": 1, "image_b_index": 2, "param": {{"mode": "and"}}, "label": "Keep the overlapping foreground between two masks."}}}}]
</tool_log>
```
- `image_a_index` (`integer`, required): Index of the first input image or mask. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `image_b_index` (`integer`, optional): Second input image or mask index. Required for mode='and'/'or'/'xor'; can be omitted only when mode='not'. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `mask_image_index` (`integer`, optional): Optional extra mask image index applied during the logical operation. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.mode` (`string`, required): Logical operation to apply pixel-wise. 'and' keeps overlap, 'or' combines regions, 'xor' highlights non-overlap, and 'not' inverts image_a without using image_b.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_copyto** - Copies pixels from a source image into a target image under a binary mask using cv2.copyTo or equivalent compositing logic.
```
<tool_log>
[{{"tool_name": "multi_copyto", "arguments": {{"source_image_index": 1, "target_image_index": 2, "mask_image_index": 3, "param": {{"invert_mask": false, "output_mode": "composite"}}, "label": "Copy the masked source region into the target image."}}}}]
</tool_log>
```
- `source_image_index` (`integer`, required): Index of the source image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `target_image_index` (`integer`, required): Index of the target image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `mask_image_index` (`integer`, required): Index of the binary or grayscale mask image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.invert_mask` (`boolean`, optional): Invert the mask before compositing. Use true when the mask marks the area to keep from the target rather than the source. Default: false.
- `param.output_mode` (`string`, optional): Output style: 'composite' copies source pixels into target under the mask; 'masked_source' returns only the masked source region on a dark background. Default: 'composite'.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_addweighted** - Blends two aligned images using cv2.addWeighted.
```
<tool_log>
[{{"tool_name": "multi_addweighted", "arguments": {{"image_a_index": 1, "image_b_index": 2, "param": {{"alpha": 0.5, "beta": 0.5, "gamma": 0.0}}, "label": "Blend two aligned images evenly."}}}}]
</tool_log>
```
- `image_a_index` (`integer`, required): Index of the first input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `image_b_index` (`integer`, required): Index of the second input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.alpha` (`number`, required): Blend weight for image_a. Higher values make image_a more visible in the weighted sum.
- `param.beta` (`number`, required): Blend weight for image_b. Higher values make image_b more visible in the weighted sum.
- `param.gamma` (`number`, optional): Scalar brightness bias added after alpha*image_a + beta*image_b. Positive values brighten the blend; default: 0.0.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_blendlinear** - Blends two images with per-pixel weight maps using cv2.blendLinear.
```
<tool_log>
[{{"tool_name": "multi_blendlinear", "arguments": {{"image_a_index": 1, "image_b_index": 2, "weight_a_image_index": 3, "weight_b_image_index": 4, "param": {{"normalize_weights": true}}, "label": "Blend two images using per-pixel weight maps."}}}}]
</tool_log>
```
- `image_a_index` (`integer`, required): Index of the first input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `image_b_index` (`integer`, required): Index of the second input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `weight_a_image_index` (`integer`, required): Index of the weight map for image_a. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `weight_b_image_index` (`integer`, required): Index of the weight map for image_b. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.normalize_weights` (`boolean`, optional): Normalize the two grayscale weight maps so they sum to 1 per pixel before blending. Default: true; set false when maps already encode 0-255 weights.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_seamless_clone** - Performs Poisson-style seamless compositing using cv2.seamlessClone.
```
<tool_log>
[{{"tool_name": "multi_seamless_clone", "arguments": {{"source_image_index": 1, "target_image_index": 2, "mask_image_index": 3, "param": {{"center_x": 320, "center_y": 240, "clone_mode": "normal"}}, "label": "Clone the masked source into the target center."}}}}]
</tool_log>
```
- `source_image_index` (`integer`, required): Index of the source image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `target_image_index` (`integer`, required): Index of the target image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `mask_image_index` (`integer`, required): Index of the binary mask for the source region. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, required): Operation-specific arguments.
- `param.center_x` (`integer`, required): X coordinate in the target image where the center of the masked source region should be placed.
- `param.center_y` (`integer`, required): Y coordinate in the target image where the center of the masked source region should be placed.
- `param.clone_mode` (`string`, optional): SeamlessClone mode. 'normal' preserves source appearance, 'mixed' favors stronger gradients from either image, and 'monochrome' transfers intensity structure. Default: 'normal'.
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

**multi_find_homography** - Estimates a projective transform between two images using cv2.findHomography.
```
<tool_log>
[{{"tool_name": "multi_find_homography", "arguments": {{"source_image_index": 1, "target_image_index": 2, "param": {{"src_points": [[100, 100], [500, 100], [500, 400], [100, 400]], "dst_points": [[120, 130], [520, 110], [510, 420], [90, 390]], "method": "ransac", "ransac_reproj_threshold": 3.0}}, "label": "Estimate a homography from four matched corner points."}}}}]
</tool_log>
```
- `source_image_index` (`integer`, required): Index of the source image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `target_image_index` (`integer`, required): Index of the target image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.src_points` (`array[array[number]]`, optional): Optional manually supplied source-image correspondence points as [[x, y], ...]. Provide together with dst_points; at least 4 points are required for homography.
- `param.dst_points` (`array[array[number]]`, optional): Optional manually supplied target-image correspondence points as [[x, y], ...], matching src_points order.
- `param.method` (`string`, optional): Robust homography estimator. 'ransac' is the default for outlier rejection, 'lmeds' uses least median of squares, and 'rho' is a RANSAC variant when available.
- `param.ransac_reproj_threshold` (`number`, optional): Maximum reprojection error in pixels for a correspondence to count as an inlier. Lower values are stricter; default: 3.0.
- `param.max_iters` (`integer`, optional): Maximum robust-estimation iterations. Increase for difficult matches with many outliers at extra cost. Default: 2000.
- `param.confidence` (`number`, optional): Desired probability that the estimated transform is based on an outlier-free sample. Higher values can require more iterations. Default: 0.995.
- `param.feature_method` (`string`, optional): Feature extractor used to build correspondences when src_points/dst_points are not provided. ORB is fast; SIFT is often more distinctive when available. Default: 'orb'.
- `param.matcher` (`string`, optional): Descriptor matcher backend used for automatic correspondences. 'bf' is simple brute-force matching; 'flann' can be faster for larger descriptor sets. Default: 'bf'.
- `param.match_mode` (`string`, optional): Descriptor match selection mode. 'knn' enables Lowe ratio filtering for fewer false matches; 'match' keeps nearest-neighbor matches directly. Default: 'knn'.
- `param.ratio_test` (`number`, optional): Lowe ratio threshold for KNN matching. Lower values are stricter and keep fewer but cleaner matches. Default: 0.75.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_estimate_affine** - Estimates a 2D affine transform between two images using cv2.estimateAffine2D or cv2.estimateAffinePartial2D.
```
<tool_log>
[{{"tool_name": "multi_estimate_affine", "arguments": {{"source_image_index": 1, "target_image_index": 2, "param": {{"src_points": [[100, 100], [500, 100], [100, 400]], "dst_points": [[120, 130], [520, 110], [90, 390]], "model": "partial", "ransac_reproj_threshold": 3.0}}, "label": "Estimate an affine transform from matched points."}}}}]
</tool_log>
```
- `source_image_index` (`integer`, required): Index of the source image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `target_image_index` (`integer`, required): Index of the target image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.src_points` (`array[array[number]]`, optional): Optional manually supplied source-image correspondence points as [[x, y], ...]. Provide together with dst_points; at least 3 points are required for affine estimation.
- `param.dst_points` (`array[array[number]]`, optional): Optional manually supplied target-image correspondence points as [[x, y], ...], matching src_points order.
- `param.model` (`string`, optional): Affine model type. 'partial' estimates translation, rotation, scale, and limited shear; 'full' estimates a full 2D affine transform. Default: 'partial'.
- `param.ransac_reproj_threshold` (`number`, optional): Maximum reprojection error in pixels for a correspondence to count as an inlier. Lower values are stricter; default: 3.0.
- `param.max_iters` (`integer`, optional): Maximum robust-estimation iterations. Increase for difficult matches with many outliers at extra cost. Default: 2000.
- `param.confidence` (`number`, optional): Desired probability that the estimated affine transform is based on an outlier-free sample. Default: 0.99.
- `param.feature_method` (`string`, optional): Feature extractor used to build correspondences when src_points/dst_points are not provided. ORB is fast; SIFT is often more distinctive when available. Default: 'orb'.
- `param.matcher` (`string`, optional): Descriptor matcher backend used for automatic correspondences. 'bf' is simple brute-force matching; 'flann' can be faster for larger descriptor sets. Default: 'bf'.
- `param.match_mode` (`string`, optional): Descriptor match selection mode. 'knn' enables Lowe ratio filtering for fewer false matches; 'match' keeps nearest-neighbor matches directly. Default: 'knn'.
- `param.ratio_test` (`number`, optional): Lowe ratio threshold for KNN matching. Lower values are stricter and keep fewer but cleaner matches. Default: 0.75.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_ecc_align** - Aligns two images by maximizing the Enhanced Correlation Coefficient with cv2.findTransformECC.
```
<tool_log>
[{{"tool_name": "multi_ecc_align", "arguments": {{"source_image_index": 1, "target_image_index": 2, "param": {{"motion_model": "affine", "number_of_iterations": 100, "epsilon": 1e-06, "gauss_filt_size": 5, "warp_output": true}}, "label": "Align the moving image to the reference image with ECC."}}}}]
</tool_log>
```
- `source_image_index` (`integer`, required): Index of the moving or source image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `target_image_index` (`integer`, required): Index of the fixed or reference image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.motion_model` (`string`, optional): Transform family optimized by ECC. Use 'translation' for shifts only, 'euclidean' for shift+rotation, 'affine' for moderate viewpoint/scale changes, and 'homography' for perspective changes. Default: 'affine'.
- `param.number_of_iterations` (`integer`, optional): Maximum ECC optimization iterations. Increase when alignment is hard but already close; default: 100.
- `param.epsilon` (`number`, optional): ECC convergence threshold. Smaller values demand finer convergence and may run longer. Default: 1e-6.
- `param.gauss_filt_size` (`integer`, optional): Gaussian smoothing kernel size used before ECC. Larger values can stabilize noisy images but reduce fine detail. Default: 5.
- `param.warp_output` (`boolean`, optional): Return a visualization blending the warped source with the target. Default: true; false returns a target copy while still reporting the transform.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_phase_correlate** - Estimates translational shift between two images using cv2.phaseCorrelate.
```
<tool_log>
[{{"tool_name": "multi_phase_correlate", "arguments": {{"image_a_index": 1, "image_b_index": 2, "param": {{"window": "hann", "return_response": true}}, "label": "Estimate translation between two same-size images."}}}}]
</tool_log>
```
- `image_a_index` (`integer`, required): Index of the first input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `image_b_index` (`integer`, required): Index of the second input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.window` (`string`, optional): Optional frequency-domain window. 'hann' reduces edge artifacts for phase correlation; 'none' uses raw images. Default: 'hann'.
- `param.return_response` (`boolean`, optional): Whether the phase-correlation response score is requested in metadata. Current implementation records the response score; higher response generally means a more reliable shift. Default: true.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_stitcher** - Builds a panorama or scan-style mosaic from multiple overlapping images using cv2.Stitcher_create.
```
<tool_log>
[{{"tool_name": "multi_stitcher", "arguments": {{"image_indices": [1, 2, 3], "param": {{"mode": "panorama", "pano_confidence_thresh": 0.5}}, "label": "Stitch overlapping images into a panorama."}}}}]
</tool_log>
```
- `image_indices` (`array[integer]`, required): Ordered or unordered list of overlapping image indices. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.mode` (`string`, optional): OpenCV stitcher mode. 'panorama' expects images from a rotating camera; 'scans' is better for flat scans or affine-like motion. Default: 'panorama'.
- `param.pano_confidence_thresh` (`number`, optional): Optional confidence threshold for accepting panorama matches. Lower values may stitch harder cases but can increase false joins.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_optical_flow** - Estimates apparent motion between two frames using dense Farneback flow or sparse pyramidal Lucas-Kanade flow.
```
<tool_log>
[{{"tool_name": "multi_optical_flow", "arguments": {{"prev_image_index": 1, "next_image_index": 2, "param": {{"method": "farneback", "win_size": 15, "max_level": 3}}, "label": "Estimate motion from the previous frame to the next frame."}}}}]
</tool_log>
```
- `prev_image_index` (`integer`, required): Index of the previous frame or reference image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `next_image_index` (`integer`, required): Index of the next frame or current image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.method` (`string`, optional): Optical-flow method. 'farneback' computes dense motion for every pixel; 'pyr_lk' tracks sparse points with pyramidal Lucas-Kanade. Default: 'farneback'.
- `param.points` (`array[array[number]]`, optional): Optional initial tracking points [[x, y], ...] for sparse Lucas-Kanade mode. If omitted, goodFeaturesToTrack selects points automatically.
- `param.win_size` (`integer`, optional): Local search window size in pixels for motion estimation. Larger windows handle larger motion but can blur local detail. Default: 15.
- `param.max_level` (`integer`, optional): Number of pyramid levels for multi-scale motion estimation. Higher values help larger displacements. Default: 3.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_background_subtraction** - Estimates foreground masks from a frame sequence using cv2.createBackgroundSubtractorMOG2 or cv2.createBackgroundSubtractorKNN.
```
<tool_log>
[{{"tool_name": "multi_background_subtraction", "arguments": {{"image_indices": [1, 2, 3], "param": {{"method": "mog2", "history": 100, "var_threshold": 16.0, "detect_shadows": true, "target_index": 0}}, "label": "Extract the foreground mask from the first frame (target_index is a 0-based offset into image_indices, NOT a registry index)."}}}}]
</tool_log>
```
- `image_indices` (`array[integer]`, required): Ordered list of video frame indices. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.method` (`string`, optional): Background-subtraction algorithm. 'mog2' uses Gaussian mixture modeling and supports shadows; 'knn' uses nearest-neighbor background modeling. Default: 'mog2'.
- `param.history` (`integer`, optional): Number of recent frames used by the background model. Larger values adapt more slowly but can be more stable.
- `param.var_threshold` (`number`, optional): MOG2 variance threshold for deciding foreground. Higher values are less sensitive and produce smaller foreground masks.
- `param.dist2_threshold` (`number`, optional): KNN squared-distance threshold for deciding foreground. Higher values are less sensitive to small appearance changes.
- `param.detect_shadows` (`boolean`, optional): Enable shadow detection in the subtractor. Useful for video scenes with moving shadows; default follows the selected method.
- `param.target_index` (`integer`, optional): Zero-based frame offset in image_indices whose foreground mask should be returned. **This stays 0-based even though image_indices are 1-based.** Default: last frame.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_template_match** - Locates a template inside a search image using cv2.matchTemplate.
```
<tool_log>
[{{"tool_name": "multi_template_match", "arguments": {{"image_index": 1, "template_image_index": 2, "param": {{"method": "ccoeff_normed", "top_k": 3, "score_threshold": 0.8}}, "label": "Find up to three strong template matches."}}}}]
</tool_log>
```
- `image_index` (`integer`, required): Index of the search image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `template_image_index` (`integer`, required): Index of the template image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `mask_image_index` (`integer`, optional): Optional template mask image index. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.method` (`string`, optional): Template matching score method. Normalized methods are easier to threshold across images; 'ccoeff_normed' is a robust default where higher is better, while 'sqdiff' methods treat lower scores as better.
- `param.top_k` (`integer`, optional): Maximum number of non-overlapping template matches to keep, sorted by score. Default: 1.
- `param.score_threshold` (`number`, optional): Optional score cutoff for keeping matches. For sqdiff methods this is a maximum allowed score; for other methods it is a minimum required score.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_feature_describe** - Detects keypoints and computes descriptors for one or more images using feature extractors such as ORB, SIFT, AKAZE, or BRISK.
```
<tool_log>
[{{"tool_name": "multi_feature_describe", "arguments": {{"image_indices": [1, 2], "param": {{"method": "orb", "max_features": 500, "scale_factor": 1.2, "n_levels": 8}}, "label": "Detect ORB features in both images."}}}}]
</tool_log>
```
- `image_indices` (`array[integer]`, required): One or more image indices to process. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.method` (`string`, optional): Feature extractor. ORB is fast and binary, SIFT is scale/rotation robust when available, AKAZE works well on nonlinear scale spaces, and BRISK is another binary keypoint option. Default: 'orb'.
- `param.max_features` (`integer`, optional): Maximum retained keypoints for detectors that support this limit. Increase for richer matching at higher cost. Default: 500.
- `param.scale_factor` (`number`, optional): Image pyramid scale factor for ORB-like methods. Smaller values sample scales more densely; default: 1.2.
- `param.n_levels` (`integer`, optional): Number of pyramid levels for ORB-like methods. More levels improve scale coverage but add cost. Default: 8.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_descriptor_match** - Matches local feature descriptors between two images using BFMatcher or FlannBasedMatcher.
```
<tool_log>
[{{"tool_name": "multi_descriptor_match", "arguments": {{"image_a_index": 1, "image_b_index": 2, "param": {{"feature_method": "orb", "matcher": "bf", "match_mode": "knn", "k": 2, "ratio_test": 0.75}}, "label": "Match ORB descriptors between two images."}}}}]
</tool_log>
```
- `image_a_index` (`integer`, required): Index of the first input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `image_b_index` (`integer`, required): Index of the second input image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.feature_method` (`string`, optional): Feature extractor used before matching. ORB/AKAZE/BRISK produce binary descriptors; SIFT produces float descriptors. Default: 'orb'.
- `param.matcher` (`string`, optional): Descriptor matcher backend. 'bf' brute-force is predictable for small sets; 'flann' can be faster for larger sets. Default: 'bf'.
- `param.match_mode` (`string`, optional): Matching strategy. 'knn' compares nearest and second-nearest matches for ratio filtering; 'match' keeps direct nearest-neighbor matches. Default: 'knn'.
- `param.norm_type` (`string`, optional): Descriptor distance norm override. Use hamming/hamming2 for binary descriptors and l2/l1 for float descriptors; omitted value is inferred from feature_method.
- `param.cross_check` (`boolean`, optional): Enable BFMatcher mutual nearest-neighbor cross-check in match mode for stricter matches. Default: false.
- `param.k` (`integer`, optional): Number of nearest neighbors requested for KNN matching. Must be at least 2 for Lowe ratio filtering; default: 2.
- `param.ratio_test` (`number`, optional): Lowe ratio threshold for filtering KNN matches. Lower values are stricter and keep fewer but more reliable matches. Default: 0.75.
- `label` (`string`, optional): Optional description for why this tool call is being made.

**multi_stereo_disparity** - Computes a disparity map from a rectified stereo pair using cv2.StereoBM_create or cv2.StereoSGBM_create.
```
<tool_log>
[{{"tool_name": "multi_stereo_disparity", "arguments": {{"left_image_index": 1, "right_image_index": 2, "param": {{"method": "sgbm", "min_disparity": 0, "num_disparities": 64, "block_size": 7, "uniqueness_ratio": 10, "speckle_window_size": 100, "speckle_range": 2}}, "label": "Compute a stereo disparity visualization."}}}}]
</tool_log>
```
- `left_image_index` (`integer`, required): Index of the left rectified image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `right_image_index` (`integer`, required): Index of the right rectified image. 1-based indices into the current image registry. Originals are 1..N (input order); tool-generated images are appended starting from N+1.
- `param` (`object`, optional): Operation-specific arguments.
- `param.method` (`string`, optional): Stereo matcher. 'bm' is block matching and faster; 'sgbm' is semi-global block matching and usually smoother/more accurate. Default: 'sgbm'.
- `param.min_disparity` (`integer`, optional): Minimum disparity search offset. Use nonzero values when the expected disparity range starts away from zero. Default: 0.
- `param.num_disparities` (`integer`, optional): Size of the disparity search range. Must be a positive multiple of 16; larger values cover more depth variation but cost more. Default: 64.
- `param.block_size` (`integer`, optional): Odd matching window size in pixels. Larger windows are smoother and more robust on textureless regions but blur depth edges. Default: 7.
- `param.uniqueness_ratio` (`integer`, optional): Margin by which the best stereo match must beat alternatives. Higher values reject ambiguous matches. Default: 10 for SGBM.
- `param.speckle_window_size` (`integer`, optional): Maximum connected disparity region size considered speckle noise. Larger values remove bigger isolated regions; 0 disables filtering.
- `param.speckle_range` (`integer`, optional): Maximum disparity variation within a speckle region. Smaller values make speckle filtering stricter; 0 disables the range test.
- `label` (`string`, optional): Optional description for why this tool call is being made.

## Multiple Tools in One Turn

You can call multiple tools at once:
```
<tool_log>
[
  {{"tool_name": "get_image_size", "arguments": {{"image_index": 1, "param": {{}}, "label": "Probe original image dimensions."}}}},
  {{"tool_name": "histogram", "arguments": {{"image_index": 1, "param": {{"mode": "clahe", "color_mode": "grayscale", "clip_limit": 2.0, "tile_grid_size": [8, 8]}}, "label": "Enhance local contrast with CLAHE."}}}}
]
</tool_log>
```

## Critical Rules (IMPORTANT!)

1. **Do NOT mix action and answer**:
   - If you use <tool_log>, do NOT include <answer> in the same response
   - Wait for results first, then answer
   - <answer> only appears when you're completely done

2. **After tools, you'll see**:
   - Image tools: "[Image 1: crop - description]" + the actual image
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
   - Do NOT make up information!

## Tips for Success

✅ **DO**:
- Think step by step in <think>
- Use simple, clear tool calls
- Wait for results before answering
- Use image_index correctly

❌ **DON'T**:
- Don't put <answer> with <tool_log> in same response
- Don't guess facts - inspect the images with tools
- Don't use wrong image_index
- Don't forget to specify required arguments

## Example Workflow

```
Turn 1:
<think>I need to know the image dimensions, then crop the text region and flip it.</think>
<tool_log>
[
  {{"tool_name": "get_image_size", "arguments": {{"image_index": 1, "param": {{}}, "label": "Probe original image dimensions."}}}},
  {{"tool_name": "flip", "arguments": {{"image_index": 1, "param": {{"direction": "horizontal"}}, "label": "mirror"}}}}
]
</tool_log>

Turn 2 (after seeing results):
<think>The cropped image shows X, and flipped image says Y. Now I can answer.</think>
<answer>
The answer is Z based on the operated image.
</answer>
```'''


def _build_tool_schema_appendix() -> str:
    tool_schema = build_atomic_tools_schema()
    return "\n\n## Unified Tool Schema\n```json\n" + json.dumps(tool_schema, ensure_ascii=False, indent=2) + "\n```"


def build_system_prompt(original_image_count: int) -> str:
    # Indices shown to the model are 1-based.
    last_original_image_index = original_image_count
    first_generated_image_index = original_image_count + 1
    second_generated_image_index = original_image_count + 2
    third_generated_image_index = original_image_count + 3

    return (
        DEEPEYES_SYSTEM_PROMPT_TEMPLATE.format(
            last_original_image_index=last_original_image_index,
            first_generated_image_index=first_generated_image_index,
            second_generated_image_index=second_generated_image_index,
            third_generated_image_index=third_generated_image_index
        )
    )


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
    tools_schema = build_atomic_tools_schema()
    tools_json = json.dumps(tools_schema, ensure_ascii=False)
    
    conversation_record = {
        "task_id": task_cfg.get("task_id", ""),
        "tools": tools_json,
        "images": image_list,
        "messages": conversation_history,
        "final_answer": final_answer,
    }
    with open(run_dir / "conversation.json", "w", encoding="utf-8") as f:
        json.dump(conversation_record, f, ensure_ascii=False, indent=2)

    # Build tool statistics
    image_tool_hist: Dict[str, int] = {}
    for ev in tool_use_list:
        tname = ev.get("tool_name", "")
        if tname in IMAGE_TOOLS:
            image_tool_hist[tname] = image_tool_hist.get(tname, 0) + 1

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
    ap.add_argument("--max_rounds", type=int, default=15, help="Max model turns")
    ap.add_argument("--max_tool_calls", type=int, default=15, help="Max total tool calls")
    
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
