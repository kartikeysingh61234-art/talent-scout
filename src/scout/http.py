"""HTTP helper shared by all jobs providers. One seam (`http_get`) so tests can stub the network.

Retries 429/5xx/timeouts with exponential backoff. Every failure surfaces as a ToolException,
which the @tool turns into a short error string for the model; the graph never crashes on it.
"""
from __future__ import annotations

import time
from typing import Any

import httpx
from langchain_core.tools import ToolException

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3


def http_get(url: str, params: dict[str, Any], headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.get(url, params=params, headers=headers or {}, timeout=25.0)


def get_json(url: str, params: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
    last_err = "unknown error"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = http_get(url, params, headers)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = f"network error ({type(exc).__name__})"
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    last_err = "API returned invalid JSON"
            elif resp.status_code in RETRY_STATUS:
                last_err = f"HTTP {resp.status_code} (rate limit or server error)"
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after.isdigit() and attempt < MAX_ATTEMPTS:
                    time.sleep(min(int(retry_after), 10))
                    continue
            elif resp.status_code in (401, 403):
                raise ToolException(f"Jobs API rejected the credentials (HTTP {resp.status_code}). Check the API key in .env.")
            else:
                raise ToolException(f"Jobs API error HTTP {resp.status_code}: {resp.text[:120]}")
        if attempt < MAX_ATTEMPTS:
            time.sleep(2 ** (attempt - 1))  # 1s, 2s
    raise ToolException(f"Jobs API failed after {MAX_ATTEMPTS} attempts: {last_err}")
