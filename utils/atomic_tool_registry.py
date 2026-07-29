from __future__ import annotations

import copy
from typing import Any, Dict, List

from atomic_state import AtomicState
from atomic_toolbox_multi import (
    _strip_internal_markers,
    build_multi_tools_schema,
    execute_tool_call as execute_multi_tool_call,
    get_tool_names as get_multi_tool_names,
)
from atomic_toolbox_single import (
    build_single_tools_schema,
    execute_tool_call as execute_single_tool_call,
    get_tool_names as get_single_tool_names,
)

SINGLE_TOOL_NAMES: List[str] = get_single_tool_names()
MULTI_TOOL_NAMES: List[str] = get_multi_tool_names()
_DUPLICATE_TOOL_NAMES = sorted(set(SINGLE_TOOL_NAMES).intersection(MULTI_TOOL_NAMES))
if _DUPLICATE_TOOL_NAMES:
    raise RuntimeError(f"Duplicate atomic tool names detected: {_DUPLICATE_TOOL_NAMES}")

_SINGLE_TOOL_NAME_SET = set(SINGLE_TOOL_NAMES)
_MULTI_TOOL_NAME_SET = set(MULTI_TOOL_NAMES)
_IMAGE_TOOL_NAMES = SINGLE_TOOL_NAMES + MULTI_TOOL_NAMES


def build_atomic_tools_schema() -> List[Dict[str, Any]]:
    # Final defence: strip any internal x-* markers before exporting to API/model.
    return _strip_internal_markers(build_single_tools_schema() + build_multi_tools_schema())


def _strip_anyof(node: Any) -> None:
    """Recursively remove ``anyOf`` nodes from a JSON Schema tree.

    Moonshot's schema dialect does not support the standard pattern of
    ``anyOf`` for conditional required fields.  Stripping ``anyOf`` makes
    all parameters optional — the tool execution layer still validates
    internally, so runtime behavior is unchanged.
    """
    if not isinstance(node, dict):
        return
    node.pop("anyOf", None)
    node.pop("oneOf", None)
    for val in node.values():
        if isinstance(val, dict):
            _strip_anyof(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    _strip_anyof(item)


def sanitize_anyof_for_moonshot(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rewrite ``anyOf`` nodes so Moonshot API accepts the tool schemas.

    Moonshot rejects schemas where ``type`` sits alongside ``anyOf`` at the
    same level; it requires ``type`` to appear inside each ``anyOf`` item.
    This is a deep-copy transform — the original list is never mutated.
    """
    tools = copy.deepcopy(tools)
    for tool in tools:
        fn = tool.get("function") or {}
        params = fn.get("parameters")
        if params:
            _strip_anyof(params)
    return tools


def execute_tool_call(state: AtomicState, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if tool_name in _SINGLE_TOOL_NAME_SET:
        return execute_single_tool_call(state, tool_name, arguments)
    if tool_name in _MULTI_TOOL_NAME_SET:
        return execute_multi_tool_call(state, tool_name, arguments)
    raise ValueError(f"Unsupported atomic image tool '{tool_name}'.")


def get_image_tool_names() -> List[str]:
    return list(_IMAGE_TOOL_NAMES)


__all__ = [
    "AtomicState",
    "build_atomic_tools_schema",
    "execute_tool_call",
    "get_image_tool_names",
    "sanitize_anyof_for_moonshot",
]
