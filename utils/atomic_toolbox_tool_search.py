from __future__ import annotations

import copy
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from atomic_tool_registry import build_atomic_tools_schema
from atomic_tool_xml_docs import TOOL_XML_DOCS

TOOL_SEARCH_NAME = "tool_search"
MAX_SEARCH_RESULTS = 5

_DEFAULT_IMAGE_TOOL_NAMES: List[str] = [
    "get_image_size",
    "crop",
    "zoom_in",
    "resize",
    "rotate",
    "flip",
    "autocontrast",
    "sharpen",
    "multi_concat",
    "multi_absdiff",
]

_CATEGORY_ALIASES = {
    "single": "single",
    "multi": "multi",
    "any": "any",
}

_QUERY_ALIASES: Dict[str, List[str]] = {
    "box": ["crop", "zoom_in", "draw_grid"],
    "boxes": ["crop", "zoom_in", "draw_grid"],
    "cell": ["draw_grid", "crop", "zoom_in"],
    "cells": ["draw_grid", "crop", "zoom_in"],
    "character": ["crop", "zoom_in", "threshold", "inrange_color", "contours"],
    "characters": ["crop", "zoom_in", "threshold", "inrange_color", "contours"],
    "align": ["multi_find_homography", "multi_estimate_affine", "multi_ecc_align", "multi_phase_correlate", "multi_stitcher"],
    "alignment": ["multi_find_homography", "multi_estimate_affine", "multi_ecc_align", "multi_phase_correlate", "multi_stitcher"],
    "blob": ["connected_components_with_stats", "contours", "grabcut", "watershed"],
    "blobs": ["connected_components_with_stats", "contours", "grabcut", "watershed"],
    "binary": ["threshold", "morphology", "connected_components_with_stats"],
    "count": ["connected_components_with_stats", "contours", "contour_area", "arc_length", "hough_circles", "hough_lines", "draw_grid", "watershed", "distance_transform", "peak_local_max"],
    "counting": ["connected_components_with_stats", "contours", "contour_area", "arc_length", "hough_circles", "hough_lines", "draw_grid", "watershed", "distance_transform", "peak_local_max"],
    "dice": ["connected_components_with_stats", "contours", "contour_area", "draw_grid"],
    "circle": ["hough_circles", "draw_circle"],
    "color": ["colorspace_gray", "colorspace_hsv", "colorspace_lab", "inrange_color", "histogram"],
    "compare": ["multi_absdiff", "multi_arithmetic", "multi_bitwise", "multi_reduce", "multi_addweighted", "multi_blendlinear", "multi_concat"],
    "comparison": ["multi_absdiff", "multi_arithmetic", "multi_bitwise", "multi_reduce", "multi_addweighted", "multi_blendlinear", "multi_concat"],
    "contrast": ["autocontrast", "histogram", "convertscaleabs"],
    "corner": ["features", "shi_tomasi", "harris"],
    "difference": ["multi_absdiff", "multi_arithmetic", "multi_bitwise"],
    "differences": ["multi_absdiff", "multi_arithmetic", "multi_bitwise"],
    "edge": ["canny", "gradients", "contours", "hough_lines", "sharpen"],
    "edges": ["canny", "gradients", "contours", "hough_lines", "sharpen"],
    "enhance": ["autocontrast", "sharpen", "denoise", "convertscaleabs"],
    "find": ["template_match", "multi_template_match", "features", "multi_descriptor_match", "contours"],
    "grid": ["draw_grid", "crop", "zoom_in", "connected_components_with_stats"],
    "grids": ["draw_grid", "crop", "zoom_in", "connected_components_with_stats"],
    "line": ["hough_lines", "draw_line", "gradients"],
    "mask": ["threshold", "inrange_color", "morphology", "multi_copyto", "multi_bitwise"],
    "match": ["template_match", "multi_template_match", "features", "multi_feature_describe", "multi_descriptor_match"],
    "motion": ["multi_optical_flow", "multi_background_subtraction", "multi_phase_correlate"],
    "noise": ["denoise", "blur", "morphology"],
    "object": ["contours", "connected_components_with_stats", "features", "grabcut"],
    "objects": ["contours", "connected_components_with_stats", "features", "grabcut"],
    "overlay": ["multi_addweighted", "multi_blendlinear", "multi_copyto", "multi_concat", "draw_grid"],
    "read": ["crop", "zoom_in", "resize", "sharpen", "autocontrast"],
    "segment": ["threshold", "grabcut", "watershed", "morphology"],
    "stitch": ["multi_stitcher", "multi_find_homography", "multi_ecc_align"],
    "stereo": ["multi_stereo_disparity"],
    "text": ["crop", "zoom_in", "resize", "sharpen", "autocontrast"],
    "time": ["hough_lines", "threshold", "crop", "zoom_in"],
    "track": ["multi_optical_flow", "multi_background_subtraction", "features", "multi_descriptor_match"],
    "tracking": ["multi_optical_flow", "multi_background_subtraction", "features", "multi_descriptor_match"],
    "video": ["multi_optical_flow", "multi_background_subtraction", "multi_reduce"],
    "warp": ["multi_find_homography", "multi_estimate_affine", "multi_ecc_align"],
}

_QUERY_PHRASE_ALIASES: Dict[str, List[str]] = {
    "connected components": ["connected_components_with_stats"],
    "connected components with stats": ["connected_components_with_stats"],
    "component stats": ["connected_components_with_stats"],
    "count objects": ["connected_components_with_stats", "contours", "contour_area", "hough_circles", "draw_grid"],
    "count repeated objects": ["connected_components_with_stats", "contours", "contour_area", "draw_grid"],
    "read text": ["crop", "zoom_in", "threshold", "inrange_color", "autocontrast", "sharpen"],
    "ocr text": ["crop", "zoom_in", "threshold", "inrange_color", "autocontrast", "sharpen"],
    "threshold text": ["threshold", "autocontrast", "histogram", "sharpen", "crop", "zoom_in"],
    "template match": ["template_match", "multi_template_match"],
    "multi template match": ["multi_template_match"],
    "feature describe": ["multi_feature_describe"],
    "descriptor match": ["multi_descriptor_match"],
    "feature match": ["multi_feature_describe", "multi_descriptor_match", "features"],
    "background subtraction": ["multi_background_subtraction"],
    "optical flow": ["multi_optical_flow"],
    "phase correlate": ["multi_phase_correlate"],
    "find homography": ["multi_find_homography"],
    "estimate affine": ["multi_estimate_affine"],
    "ecc align": ["multi_ecc_align"],
    "stereo disparity": ["multi_stereo_disparity"],
    "seamless clone": ["multi_seamless_clone"],
    "blend linear": ["multi_blendlinear"],
    "add weighted": ["multi_addweighted"],
    "masked copy": ["multi_copyto"],
    "draw grid": ["draw_grid"],
    "draw line": ["draw_line"],
    "draw circle": ["draw_circle"],
    "distance transform": ["distance_transform"],
    "peak local max": ["peak_local_max"],
    "local maxima": ["peak_local_max"],
    "marker watershed": ["watershed", "peak_local_max", "distance_transform"],
    "marker based watershed": ["watershed", "peak_local_max", "distance_transform"],
    "separate touching": ["watershed", "distance_transform", "peak_local_max"],
    "touching circles": ["watershed", "distance_transform", "peak_local_max", "hough_circles"],
    "overlapping objects": ["watershed", "distance_transform", "peak_local_max", "connected_components_with_stats"],
    "count circles": ["watershed", "distance_transform", "peak_local_max", "hough_circles", "connected_components_with_stats"],
    "hough lines": ["hough_lines"],
    "hough circles": ["hough_circles"],
    "color space gray": ["colorspace_gray"],
    "color space hsv": ["colorspace_hsv"],
    "color space lab": ["colorspace_lab"],
}


def _build_tool_search_function() -> Dict[str, Any]:
    return {
        "name": TOOL_SEARCH_NAME,
        "description": (
            "Search and activate specialized OpenCV-based image tools by exact name or "
            "natural-language intent. Tools returned by this search are added to your "
            "callable set in subsequent turns; their full parameter schemas will appear "
            "in the next-turn tool list automatically. "
            "Available tools (entries marked with † are already in your default callable "
            "set and need NOT be searched): "
            "**Single Image tools**: get_image_size†, crop†, zoom_in†, resize†, rotate†, flip†, autocontrast†, sharpen†, "
            "colorspace_gray, colorspace_hsv, colorspace_lab, translate, blur, threshold, morphology, gradients, canny, "
            "pyramid, contours, draw_line, contour_area, arc_length, approx_poly, histogram, dft, template_match, "
            "hough_lines, hough_circles, watershed, distance_transform, peak_local_max, grabcut, features, denoise, inpaint, inrange_color, floodfill, "
            "connected_components_with_stats, convertscaleabs, draw_circle, draw_grid, invert. "
            "**Multi Image tools**: multi_concat†, multi_absdiff†, "
            "multi_arithmetic, multi_reduce, multi_bitwise, multi_copyto, multi_addweighted, multi_blendlinear, "
            "multi_seamless_clone, multi_find_homography, multi_estimate_affine, multi_ecc_align, "
            "multi_phase_correlate, multi_stitcher, multi_optical_flow, multi_background_subtraction, "
            "multi_template_match, multi_feature_describe, multi_descriptor_match, multi_stereo_disparity."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language or keyword description of the needed image operation.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of tools to return. Defaults to 5 and is capped at 5.",
                    "default": MAX_SEARCH_RESULTS,
                    "minimum": 1,
                    "maximum": MAX_SEARCH_RESULTS,
                },
                "category": {
                    "type": "string",
                    "enum": ["single", "multi", "any"],
                    "description": "Restrict search to single-image tools, multi-image tools, or any tool.",
                    "default": "any",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }


def build_tool_search_schema() -> List[Dict[str, Any]]:
    return [{"type": "function", "function": _build_tool_search_function()}]


def _schema_by_name() -> Dict[str, Dict[str, Any]]:
    schemas = {tool["function"]["name"]: tool for tool in build_atomic_tools_schema()}
    schemas[TOOL_SEARCH_NAME] = build_tool_search_schema()[0]
    return schemas


def get_default_tool_names() -> List[str]:
    return [TOOL_SEARCH_NAME] + list(_DEFAULT_IMAGE_TOOL_NAMES)


def build_default_atomic_tools_schema() -> List[Dict[str, Any]]:
    schemas = _schema_by_name()
    return [copy.deepcopy(schemas[name]) for name in get_default_tool_names() if name in schemas]


def get_tool_schema_by_name(name: str) -> Optional[Dict[str, Any]]:
    schema = _schema_by_name().get(name)
    return copy.deepcopy(schema) if schema is not None else None


def _tool_category(tool_name: str) -> str:
    return "multi" if tool_name.startswith("multi_") else "single"


def _normalize_category(category: Any) -> str:
    key = str(category or "any").strip().lower()
    return _CATEGORY_ALIASES.get(key, "any")


def _clamp_max_results(max_results: Any) -> int:
    try:
        value = int(max_results)
    except (TypeError, ValueError):
        value = MAX_SEARCH_RESULTS
    return max(0, min(MAX_SEARCH_RESULTS, value))


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _normalize_phrase(text: str) -> str:
    return " ".join(_tokens(text))


def _iter_schema_text(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_schema_text(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_schema_text(child)
    elif isinstance(value, (str, int, float, bool)):
        yield str(value)


def _expanded_query_tokens(query: str) -> Tuple[List[str], List[str]]:
    base_tokens = _tokens(query)
    expanded = list(base_tokens)
    phrases = [p for p in [_normalize_phrase(query)] if p]

    normalized_query = _normalize_phrase(query)
    for phrase, aliases in _QUERY_PHRASE_ALIASES.items():
        normalized_phrase = _normalize_phrase(phrase)
        if normalized_phrase and normalized_phrase in normalized_query:
            phrases.append(normalized_phrase)
            for alias in aliases:
                phrases.append(_normalize_phrase(alias))
                expanded.extend(_tokens(alias))

    for token in base_tokens:
        for alias in _QUERY_ALIASES.get(token, []):
            phrases.append(_normalize_phrase(alias))
            expanded.extend(_tokens(alias))

    if "two" in base_tokens or "multiple" in base_tokens or "images" in base_tokens:
        expanded.extend(["multi", "image", "images", "concat", "absdiff"])
        phrases.extend(["multi", "multiple images"])

    return list(dict.fromkeys(expanded)), list(dict.fromkeys(p for p in phrases if p))


def _searchable_text(tool: Dict[str, Any]) -> Tuple[str, List[str]]:
    function = tool.get("function", {})
    name = str(function.get("name", ""))
    chunks = [name.replace("_", " "), name, str(function.get("description", ""))]
    parameters = function.get("parameters", {})
    chunks.extend(_iter_schema_text(parameters))
    text = " ".join(chunks).lower()
    return text, _tokens(text)


def _tool_name_variants(name: str) -> List[str]:
    lowered = name.lower().strip()
    stripped_multi = lowered.removeprefix("multi_")
    stripped_stats = lowered.removesuffix("_with_stats")
    variants = {
        lowered,
        lowered.replace("_", " "),
        stripped_multi,
        stripped_multi.replace("_", " "),
        stripped_stats,
        stripped_stats.replace("_", " "),
    }
    return [v for v in variants if v]


def _score_tool(query: str, tool: Dict[str, Any]) -> float:
    function = tool.get("function", {})
    name = str(function.get("name", ""))
    name_text = name.lower().replace("_", " ")
    category = _tool_category(name)
    text, text_tokens = _searchable_text(tool)
    text_token_set = set(text_tokens)
    query_tokens, query_phrases = _expanded_query_tokens(query)
    normalized_query = _normalize_phrase(query)
    normalized_text = _normalize_phrase(text)
    tool_name_variants = _tool_name_variants(name)

    score = 0.0
    raw_query = " ".join(_tokens(query))
    if raw_query and raw_query in name_text:
        score += 12.0
    if raw_query and raw_query in text:
        score += 4.0
    if normalized_query and normalized_query in tool_name_variants:
        score += 24.0

    for phrase in query_phrases:
        if phrase in tool_name_variants:
            score += 10.0
        elif phrase and phrase in normalized_text:
            score += 1.5

    for token in query_tokens:
        if not token:
            continue
        token_score = 0.0
        if token == name.lower() or token == name_text:
            token_score += 10.0
        if token in name.lower().split("_"):
            token_score += 6.0
        if token in name.lower():
            token_score += 4.0
        if token in text_token_set:
            token_score += 2.0
        elif len(token) > 3 and any(t.startswith(token) or token.startswith(t) for t in text_token_set):
            token_score += 1.0
        if token in text:
            token_score += 0.5
        score += token_score

    base_tokens = set(_tokens(query))
    if category == "multi" and ({"two", "both", "multiple", "images", "compare"} & base_tokens):
        score += 3.0
    return score


def _required_args(tool: Dict[str, Any]) -> List[str]:
    parameters = tool.get("function", {}).get("parameters", {})
    required = parameters.get("required", [])
    return [str(item) for item in required if isinstance(item, str)]


def _short_description(tool: Dict[str, Any]) -> str:
    description = str(tool.get("function", {}).get("description", "")).strip()
    if len(description) <= 240:
        return description
    return description[:237].rstrip() + "..."


def search_atomic_tools(query: str, max_results: int = MAX_SEARCH_RESULTS, category: str = "any") -> Dict[str, Any]:
    query_text = str(query or "").strip()
    limit = _clamp_max_results(max_results)
    selected_category = _normalize_category(category)
    if limit <= 0 or not query_text:
        return {
            "ok": "true",
            "query": query_text,
            "category": selected_category,
            "max_results": limit,
            "results": [],
        }

    scored: List[Tuple[float, str, Dict[str, Any]]] = []
    for tool in build_atomic_tools_schema():
        name = str(tool.get("function", {}).get("name", ""))
        tool_category = _tool_category(name)
        if selected_category != "any" and tool_category != selected_category:
            continue
        score = _score_tool(query_text, tool)
        if score > 0:
            scored.append((score, name, tool))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results: List[Dict[str, Any]] = []
    for score, name, tool in scored[:limit]:
        results.append(
            {
                "tool_name": name,
                "category": _tool_category(name),
                "description": _short_description(tool),
                "required_args": _required_args(tool),
                "score": round(float(score), 3),
                "schema": copy.deepcopy(tool),
            }
        )

    return {
        "ok": "true",
        "query": query_text,
        "category": selected_category,
        "max_results": limit,
        "results": results,
    }


def build_xml_search_response(
    query: str,
    search_out: Dict[str, Any],
    already_documented: Iterable[str],
) -> Tuple[str, str, List[str]]:
    """Build the user-message text and a short conversation log for a tool_search hit.

    Used by the deepeyes/thyme runners (XML <tool_log> protocol) to replace the
    previous "dump full search_out JSON" behavior with a compact response that
    includes per-tool XML usage docs only on first encounter.

    Returns:
        (user_text, short_log, newly_documented_names)
        - user_text: full text to append as a user message (may contain doc blocks).
        - short_log: one-line ref for conversation_history's tool_response slot.
        - newly_documented_names: tool names whose docs were included this turn;
          callers should merge these into their already_documented set.
    """
    documented = set(already_documented)
    results = search_out.get("results") or []

    activated_names: List[str] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        name = str(item.get("tool_name", "")).strip()
        if name and name != TOOL_SEARCH_NAME:
            activated_names.append(name)

    if not activated_names:
        text = (
            f"tool_search returned 0 tools for query={query!r}. "
            "Try different keywords (e.g. 'edge detection', 'connected components', "
            "'optical flow', 'template match')."
        )
        return text, "[tool_search returned 0 tools]", []

    new_docs: List[str] = []
    new_names: List[str] = []
    repeat_names: List[str] = []
    for name in activated_names:
        if name in documented:
            repeat_names.append(name)
            continue
        doc = TOOL_XML_DOCS.get(name)
        if doc is None:
            new_docs.append(
                f"**{name}** - (no XML usage doc available; refer to required_args.)"
            )
        else:
            new_docs.append(doc)
        new_names.append(name)

    parts: List[str] = [
        f"tool_search returned {len(activated_names)} tool(s) and added them to your "
        f"callable tools: {', '.join(activated_names)}."
    ]
    if new_docs:
        parts.append("")
        parts.append("Usage of newly activated tools:")
        parts.append("")
        parts.append("\n\n".join(new_docs))
    if repeat_names:
        parts.append("")
        parts.append(
            f"Note: {', '.join(repeat_names)} were already documented earlier in this "
            "session; their usage docs are not repeated."
        )
    user_text = "\n".join(parts)
    short_log = (
        f"[tool_search returned {len(activated_names)} tools: "
        f"{', '.join(activated_names)}]"
    )
    return user_text, short_log, new_names


__all__ = [
    "TOOL_SEARCH_NAME",
    "build_default_atomic_tools_schema",
    "build_tool_search_schema",
    "build_xml_search_response",
    "get_default_tool_names",
    "get_tool_schema_by_name",
    "search_atomic_tools",
]
