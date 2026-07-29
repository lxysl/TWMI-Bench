#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dynamic tool configuration for per-task tool subsets in TWMI-Bench.

Loads a JSON config file that defines tool profiles, defaults, and per-task
overrides.  The runner uses this to restrict the tool set available to the
model on each VQA task.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from atomic_tool_registry import (
    build_atomic_tools_schema,
    get_image_tool_names,
)

# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------

_ALL_TOOL_NAMES: List[str] = get_image_tool_names()
_ALL_TOOL_NAME_SET: Set[str] = set(_ALL_TOOL_NAMES)
_ALL_SINGLE_NAMES: List[str] = [n for n in _ALL_TOOL_NAMES if not n.startswith("multi_")]
_ALL_MULTI_NAMES: List[str] = [n for n in _ALL_TOOL_NAMES if n.startswith("multi_")]

# Special profile values that expand to dynamic sets.
_SPECIAL_PROFILES = {"__ALL__", "__ALL_SINGLE__", "__ALL_MULTI__"}


def _expand_special(value: str) -> List[str]:
    """Expand ``__ALL__`` / ``__ALL_SINGLE__`` / ``__ALL_MULTI__`` to tool name lists."""
    if value == "__ALL__":
        return list(_ALL_TOOL_NAMES)
    if value == "__ALL_SINGLE__":
        return list(_ALL_SINGLE_NAMES)
    if value == "__ALL_MULTI__":
        return list(_ALL_MULTI_NAMES)
    raise ValueError(f"Unknown special profile value: {value}")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ToolResolutionResult:
    """Outcome of resolving which tools are available for a given task."""

    tool_names: List[str]
    warnings: List[str] = field(default_factory=list)
    source: str = "defaults"  # "override_tools" | "override_profile" | "defaults"
    profile_used: Optional[str] = None


# ---------------------------------------------------------------------------
# Config class
# ---------------------------------------------------------------------------

class DynamicToolConfig:
    """Load a tool-config JSON and resolve per-task tool subsets.

    Config JSON structure::

        {
            "profiles": {
                "basic": ["crop", "zoom_in", ...],
                "full": "__ALL__",
                ...
            },
            "defaults": {
                "profile": "full",
                "extra_tools": [],
                "exclude_tools": []
            },
            "task_overrides": {
                "task_42": {"tools": ["crop", "zoom_in"]},
                "task_99": {"profile": "basic", "extra_tools": ["denoise"], "exclude_tools": ["blur"]},
                "task_100": {"extra_tools": ["denoise"]},
                ...
            }
        }
    """

    def __init__(self, config_path: Path) -> None:
        self._config_path = Path(config_path)
        with open(self._config_path, "r", encoding="utf-8") as f:
            self._raw: Dict[str, Any] = json.load(f)

        self._profiles: Dict[str, Any] = self._raw.get("profiles", {})
        self._defaults: Dict[str, Any] = self._raw.get("defaults", {})
        self._task_overrides: Dict[str, Any] = self._raw.get("task_overrides", {})

        # Pre-validate all profile tool names at init time.
        self.init_warnings: List[str] = []
        self._init_warnings_consumed = False
        self._validate_profiles()

    # ----- validation -----

    def _validate_profiles(self) -> None:
        """Check every profile's tool names against the registry at load time."""
        for profile_name, value in self._profiles.items():
            if isinstance(value, str) and value in _SPECIAL_PROFILES:
                continue  # __ALL__ etc. are always valid
            if isinstance(value, list):
                for name in value:
                    if name not in _ALL_TOOL_NAME_SET:
                        self.init_warnings.append(
                            f"Profile '{profile_name}' contains invalid tool name: '{name}'"
                        )

    # ----- public API -----

    def get_all_registered_tool_names(self) -> Set[str]:
        """Return the full set of registered atomic tool names."""
        return set(_ALL_TOOL_NAME_SET)

    def resolve_tools_for_task(self, task_id: str) -> ToolResolutionResult:
        """Resolve which tools are available for *task_id*.

        Priority (highest to lowest):

        1. ``task_overrides[task_id].tools`` — direct list, skip everything else
        2. ``task_overrides[task_id].profile`` — expand, merge extra, remove exclude
        3. ``task_overrides[task_id]`` with only ``extra_tools`` / ``exclude_tools``
           — use ``defaults.profile`` as base, then apply extra/exclude
        4. Empty override ``{}`` — fall through to defaults
        5. No matching override — use ``defaults``
        """
        warnings: List[str] = []

        # Drain init_warnings on the first call.
        if not self._init_warnings_consumed:
            warnings.extend(self.init_warnings)
            self.init_warnings = []
            self._init_warnings_consumed = True

        override = self._task_overrides.get(task_id)

        # --- Case: override with direct ``tools`` list -----------------------
        if override and "tools" in override:
            raw_tools: List[str] = override["tools"]
            validated, bad = self._validate_tool_list(raw_tools)
            if bad:
                warnings.append(
                    f"task_overrides['{task_id}'].tools contains invalid names: {bad}"
                )
            result = ToolResolutionResult(
                tool_names=validated,
                warnings=warnings,
                source="override_tools",
                profile_used=None,
            )
            self._check_empty(result, task_id)
            return result

        # --- Case: override with ``profile`` ---------------------------------
        if override and "profile" in override:
            profile_name = override["profile"]
            base_tools = self._expand_profile(profile_name)
            base_tools = self._merge_extra_exclude(
                base_tools,
                override.get("extra_tools", []),
                override.get("exclude_tools", []),
                warnings,
                f"task_overrides['{task_id}']",
            )
            result = ToolResolutionResult(
                tool_names=base_tools,
                warnings=warnings,
                source="override_profile",
                profile_used=profile_name,
            )
            self._check_empty(result, task_id)
            return result

        # --- Case: override with only extra/exclude (no profile, no tools) ---
        has_extra = override and "extra_tools" in override
        has_exclude = override and "exclude_tools" in override
        if has_extra or has_exclude:
            default_profile = self._defaults.get("profile", "__ALL__")
            base_tools = self._expand_profile(default_profile)
            # Also apply defaults-level extra/exclude first…
            base_tools = self._merge_extra_exclude(
                base_tools,
                self._defaults.get("extra_tools", []),
                self._defaults.get("exclude_tools", []),
                warnings,
                "defaults",
            )
            # …then the override-level extra/exclude.
            base_tools = self._merge_extra_exclude(
                base_tools,
                (override or {}).get("extra_tools", []),
                (override or {}).get("exclude_tools", []),
                warnings,
                f"task_overrides['{task_id}']",
            )
            result = ToolResolutionResult(
                tool_names=base_tools,
                warnings=warnings,
                source="override_profile",
                profile_used=default_profile,
            )
            self._check_empty(result, task_id)
            return result

        # --- Case: empty override or no override → use defaults --------------
        default_profile = self._defaults.get("profile", "__ALL__")
        base_tools = self._expand_profile(default_profile)
        base_tools = self._merge_extra_exclude(
            base_tools,
            self._defaults.get("extra_tools", []),
            self._defaults.get("exclude_tools", []),
            warnings,
            "defaults",
        )
        result = ToolResolutionResult(
            tool_names=base_tools,
            warnings=warnings,
            source="defaults",
            profile_used=default_profile,
        )
        self._check_empty(result, task_id)
        return result

    # ----- helpers -----

    def _expand_profile(self, profile_name: str) -> List[str]:
        """Expand a profile name to a list of tool names."""
        if profile_name in _SPECIAL_PROFILES:
            return _expand_special(profile_name)
        if profile_name not in self._profiles:
            raise ValueError(f"Unknown profile: '{profile_name}'")
        value = self._profiles[profile_name]
        if isinstance(value, str) and value in _SPECIAL_PROFILES:
            return _expand_special(value)
        if isinstance(value, list):
            return list(value)
        raise ValueError(
            f"Profile '{profile_name}' has unsupported value type: {type(value).__name__}"
        )

    def _validate_tool_list(self, names: List[str]) -> tuple:
        """Return (valid_names, invalid_names) preserving order."""
        valid: List[str] = []
        invalid: List[str] = []
        for n in names:
            if n in _ALL_TOOL_NAME_SET:
                valid.append(n)
            else:
                # __ALL__ etc. are NOT valid in a ``tools`` list
                invalid.append(n)
        return valid, invalid

    def _merge_extra_exclude(
        self,
        base: List[str],
        extra: List[str],
        exclude: List[str],
        warnings: List[str],
        ctx_label: str,
    ) -> List[str]:
        """Add *extra* tools and remove *exclude* tools from *base*."""
        result_set = set(base)
        if extra:
            for name in extra:
                if name not in _ALL_TOOL_NAME_SET:
                    warnings.append(
                        f"{ctx_label}.extra_tools contains invalid tool name: '{name}'"
                    )
                else:
                    result_set.add(name)
        if exclude:
            for name in exclude:
                if name not in _ALL_TOOL_NAME_SET:
                    warnings.append(
                        f"{ctx_label}.exclude_tools contains invalid tool name: '{name}'"
                    )
                else:
                    result_set.discard(name)
        # Preserve a stable order: follow the canonical registry order for tools
        # that come from the base, then append extras that weren't in base.
        ordered: List[str] = [n for n in _ALL_TOOL_NAMES if n in result_set]
        return ordered

    @staticmethod
    def _check_empty(result: ToolResolutionResult, task_id: str) -> None:
        if not result.tool_names:
            result.warnings.append(f"resolved tool set is empty for task {task_id}")


# ---------------------------------------------------------------------------
# Schema / prompt builders
# ---------------------------------------------------------------------------

def build_filtered_tools_schema(tool_names: List[str]) -> List[Dict[str, Any]]:
    """Return the OpenAI-format tool schema list filtered to *tool_names*.

    Preserves the original order from ``build_atomic_tools_schema()``.
    """
    name_set = set(tool_names)
    return [
        t for t in build_atomic_tools_schema()
        if (t.get("function") or {}).get("name") in name_set
    ]


def build_dynamic_system_prompt(tool_names: List[str], original_image_count: int) -> str:
    """Generate the system prompt with only the listed tools.

    Mirrors the structure of ``SYSTEM_PROMPT_TEMPLATE`` in the original runner
    but dynamically enumerates available tools and conditionally includes
    tool-specific guidance.  When *tool_names* is empty the prompt switches to
    a direct-answer mode (no tool instructions).
    """
    if not tool_names:
        return _build_no_tools_prompt(original_image_count)

    single_tools = [n for n in tool_names if not n.startswith("multi_")]
    multi_tools = [n for n in tool_names if n.startswith("multi_")]
    tool_name_set = set(tool_names)

    # Index placeholders (1-based)
    last_original_image_index = original_image_count
    first_generated_image_index = original_image_count + 1
    second_generated_image_index = original_image_count + 2
    third_generated_image_index = original_image_count + 3

    # Build tool listing section
    tool_sections: List[str] = []
    if single_tools:
        tool_sections.append(f"1. **Single Image tools**: {', '.join(single_tools)}")
    if multi_tools:
        idx = 2 if single_tools else 1
        tool_sections.append(f"{idx}. **Multi Image tools**: {', '.join(multi_tools)}")

    tool_listing = "\n".join(tool_sections)

    # Conditional crop/zoom_in guidance
    has_crop_or_zoom = "crop" in tool_name_set or "zoom_in" in tool_name_set
    crop_zoom_rules: List[str] = []
    if has_crop_or_zoom:
        applicable = [n for n in ("Crop", "zoom_in") if n.lower() in tool_name_set]
        size_hint = ""
        if "get_image_size" in tool_name_set:
            size_hint = "\n   - If the image dimensions are unknown, call get_image_size first."
        crop_zoom_rules.append(
            f"4. **{' / '.join(applicable)} coordinates (absolute pixels)**:\n"
            f"   - param MUST be {{\"x1\": ..., \"y1\": ..., \"x2\": ..., \"y2\": ...}}\n"
            f"   - These are absolute pixel coordinates in the source image's pixel grid.\n"
            f"     (x1, y1) is the inclusive top-left corner; (x2, y2) is the exclusive bottom-right corner.\n"
            f"   - Constraints: 0 <= x1 < x2 <= image_width, 0 <= y1 < y2 <= image_height."
            f"{size_hint}"
        )

    # Build numbered critical rules
    next_rule = 4 if not crop_zoom_rules else 5
    always_use_tools_rule = (
        f"{next_rule}. **ALWAYS use tools, NEVER guess**:\n"
        f"   - Use image tools to examine the image carefully\n"
        f"   - Do NOT make up information!"
    )
    extra_rules = "\n\n".join(crop_zoom_rules + [always_use_tools_rule])

    prompt = f"""You are a multimodal reasoning agent that solves visual questions step by step.

You have access to:
{tool_listing}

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

{extra_rules}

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
- Don't forget to specify required arguments"""

    return prompt


def _build_no_tools_prompt(original_image_count: int) -> str:
    """Generate a direct-answer system prompt when no tools are available."""
    last_original_image_index = original_image_count
    return f"""You are a multimodal reasoning agent that solves visual questions step by step.

No image processing tools are available for this task. You must answer based on direct visual inspection of the provided images.

## Image Management

- Original input images use the indices shown in the user message.
- Image 1 - {last_original_image_index} = original input image

## Workflow

1. **Observe**: Look at the images carefully
2. **Think**: Reason step by step about what you see
3. **Answer**: Give your final answer

## Answer Format

Use EXACT format: <answer>YOUR_FINAL_ANSWER</answer>"""
