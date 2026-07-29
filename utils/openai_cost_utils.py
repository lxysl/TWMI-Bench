from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional


def is_openai_reasoning_model(model: str) -> bool:
    name = (model or "").lower()
    return name.startswith(("o1", "o3", "o4", "gpt-5"))


def normalize_reasoning_effort(reasoning_effort: Optional[str]) -> Optional[str]:
    if reasoning_effort is None:
        return None
    effort = reasoning_effort.strip().lower()
    if not effort or effort in {"api-default", "default", "omit"}:
        return None
    return effort


def build_chat_completion_kwargs(
    *,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_completion_tokens: int,
    reasoning_effort: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }

    if is_openai_reasoning_model(model):
        kwargs["max_completion_tokens"] = max_completion_tokens
        normalized_effort = normalize_reasoning_effort(reasoning_effort)
        if normalized_effort is not None:
            kwargs["reasoning_effort"] = normalized_effort
    else:
        kwargs["temperature"] = temperature
        kwargs["max_tokens"] = max_completion_tokens

    if tools is not None:
        kwargs["tools"] = tools
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice

    return kwargs


def extract_response_usage(resp: Any) -> Dict[str, int]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0) or 0)
    completion_tokens = int(
        getattr(usage, "completion_tokens", 0) or getattr(usage, "output_tokens", 0) or 0
    )
    total_tokens = int(getattr(usage, "total_tokens", 0) or prompt_tokens + completion_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def add_usage(usage: Dict[str, int], resp: Any) -> Dict[str, int]:
    item = extract_response_usage(resp)
    usage["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0) + item["prompt_tokens"]
    usage["completion_tokens"] = int(usage.get("completion_tokens", 0) or 0) + item["completion_tokens"]
    usage["total_tokens"] = int(usage.get("total_tokens", 0) or 0) + item["total_tokens"]
    return item


def estimate_newapi_quota(
    usage: Dict[str, int],
    *,
    model_ratio: float = 0.55,
    group_ratio: float = 0.3,
    completion_ratio: float = 4.0,
) -> int:
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    quota = (prompt_tokens + completion_tokens * completion_ratio) * model_ratio * group_ratio
    return int(math.ceil(quota))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _newapi_root_from_base_url(base_url: str) -> str:
    base = (base_url or "").rstrip("/")
    for suffix in ("/v1/chat/completions", "/v1/responses", "/v1"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def _extract_log_rows(body: Any) -> List[Dict[str, Any]]:
    if isinstance(body, list):
        return [x for x in body if isinstance(x, dict)]
    if not isinstance(body, dict):
        return []

    for key in ("data", "items", "logs", "rows", "records"):
        value = body.get(key)
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]
        if isinstance(value, dict):
            nested = _extract_log_rows(value)
            if nested:
                return nested
    return []


def _row_request_key(row: Dict[str, Any]) -> str:
    for key in ("request_id", "id", "requestId"):
        value = row.get(key)
        if value:
            return str(value)
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def _slim_log_row(row: Dict[str, Any]) -> Dict[str, Any]:
    keep = {
        "id",
        "request_id",
        "model_name",
        "quota",
        "prompt_tokens",
        "completion_tokens",
        "use_time",
        "created_at",
        "created_time",
        "createdAt",
        "error_code",
        "type",
    }
    slim = {k: row.get(k) for k in keep if k in row}
    other = row.get("other")
    if isinstance(other, str):
        try:
            other = json.loads(other)
        except json.JSONDecodeError:
            other = None
    if isinstance(other, dict):
        slim["other"] = {
            k: other.get(k)
            for k in ("model_ratio", "group_ratio", "completion_ratio", "request_path")
            if k in other
        }
    return slim


class NewAPICostTracker:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        enabled: bool,
        retries: int = 3,
        retry_delay_seconds: float = 0.6,
        log_size: int = 20,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.enabled = enabled and bool(api_key) and bool(base_url)
        self.retries = max(1, retries)
        self.retry_delay_seconds = max(0.0, retry_delay_seconds)
        self.log_size = max(1, log_size)
        self.seen_request_keys: set[str] = set()

    @classmethod
    def from_env(cls, *, model: str) -> "NewAPICostTracker":
        base_url = os.environ.get("OPENAI_BASE_URL", "")
        api_key = os.environ.get("OPENAI_API_KEY", "")
        enabled_env = os.environ.get("ENABLE_NEWAPI_COST_LOG")
        if enabled_env is None:
            enabled = "api.bbww.top" in base_url
        else:
            enabled = enabled_env.strip().lower() not in {"0", "false", "no", "off"}

        retries = int(os.environ.get("NEWAPI_COST_LOG_RETRIES", "3") or "3")
        retry_delay = float(os.environ.get("NEWAPI_COST_LOG_RETRY_DELAY_SECONDS", "0.6") or "0.6")
        log_size = int(os.environ.get("NEWAPI_COST_LOG_SIZE", "20") or "20")
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            enabled=enabled,
            retries=retries,
            retry_delay_seconds=retry_delay,
            log_size=log_size,
        )

    def _fetch_logs(self) -> List[Dict[str, Any]]:
        root = _newapi_root_from_base_url(self.base_url)
        url = f"{root}/api/log/token?p=0&size={self.log_size}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.api_key}"})
        req.add_header("Accept", "application/json")
        req.add_header("User-Agent", "curl/8.0.0")
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return _extract_log_rows(body)

    def _find_match(
        self,
        logs: Iterable[Dict[str, Any]],
        *,
        response_id: str,
        usage: Dict[str, int],
    ) -> Optional[Dict[str, Any]]:
        candidates = [row for row in logs if _row_request_key(row) not in self.seen_request_keys]
        if response_id:
            for row in candidates:
                if str(row.get("request_id") or row.get("id") or row.get("requestId") or "") == response_id:
                    return row

        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        model_l = (self.model or "").lower()
        for row in candidates:
            row_model = str(row.get("model_name") or row.get("model") or "").lower()
            if model_l and row_model and model_l not in row_model and row_model not in model_l:
                continue
            if int(row.get("prompt_tokens") or 0) != prompt_tokens:
                continue
            if int(row.get("completion_tokens") or 0) != completion_tokens:
                continue
            return row
        return None

    def record_chat_completion(
        self,
        *,
        resp: Any,
        started_at: float,
        ended_at: float,
        label: str,
    ) -> Dict[str, Any]:
        usage = extract_response_usage(resp)
        response_id = str(getattr(resp, "id", "") or "")
        record: Dict[str, Any] = {
            "label": label,
            "response_id": response_id,
            "model": str(getattr(resp, "model", "") or self.model),
            "started_at": datetime.fromtimestamp(started_at, timezone.utc).isoformat(),
            "ended_at": datetime.fromtimestamp(ended_at, timezone.utc).isoformat(),
            "duration_seconds": round(max(0.0, ended_at - started_at), 3),
            "usage": usage,
            "estimated_newapi_quota": estimate_newapi_quota(usage),
            "billable_quota": estimate_newapi_quota(usage),
            "billable_quota_source": "estimated",
            "newapi_log_status": "disabled",
        }

        if not self.enabled:
            return record

        record["newapi_log_status"] = "not_found"
        last_error = ""
        for attempt in range(self.retries):
            if attempt:
                time.sleep(self.retry_delay_seconds)
            try:
                row = self._find_match(self._fetch_logs(), response_id=response_id, usage=usage)
                if row is None:
                    continue
                key = _row_request_key(row)
                self.seen_request_keys.add(key)
                slim = _slim_log_row(row)
                record["newapi_log"] = slim
                record["newapi_quota"] = int(row.get("quota") or 0)
                record["billable_quota"] = record["newapi_quota"]
                record["billable_quota_source"] = "newapi_log"
                record["newapi_log_status"] = "matched"
                return record
            except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
                last_error = str(exc)

        if last_error:
            record["newapi_log_status"] = "error"
            record["newapi_log_error"] = last_error
        return record


def summarize_cost(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    usage = {"api_calls": len(records), "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    estimated_quota = 0
    billable_quota = 0
    matched_quota = 0
    matched_count = 0

    for record in records:
        item_usage = record.get("usage") or {}
        usage["prompt_tokens"] += int(item_usage.get("prompt_tokens", 0) or 0)
        usage["completion_tokens"] += int(item_usage.get("completion_tokens", 0) or 0)
        usage["total_tokens"] += int(item_usage.get("total_tokens", 0) or 0)
        estimated_quota += int(record.get("estimated_newapi_quota", 0) or 0)
        billable_quota += int(record.get("billable_quota", record.get("estimated_newapi_quota", 0)) or 0)
        if record.get("newapi_log_status") == "matched":
            matched_count += 1
            matched_quota += int(record.get("newapi_quota", 0) or 0)

    return {
        "recorded_at": _utc_now(),
        "usage": usage,
        "estimated_newapi_quota": estimated_quota,
        "billable_quota": billable_quota,
        "billable_quota_source": "newapi_log" if matched_count == len(records) and records else "estimated_or_partial",
        "newapi_quota": matched_quota if matched_count else None,
        "newapi_log_matched_calls": matched_count,
        "newapi_log_total_calls": len(records),
        "newapi_log_missing_calls": len(records) - matched_count,
    }
