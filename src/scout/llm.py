"""LLM access in one place: provider-agnostic, with retry + optional fallback model.

Nodes never build models themselves; they call `call_structured` (Pydantic output) or
`get_tool_model` (model with the jobs tool bound). Tests monkeypatch exactly these two.
"""
from __future__ import annotations

import logging
import socket
from functools import lru_cache
from typing import TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from . import config
from .tools import search_jobs

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Some networks have a broken IPv6 route that makes connections hang while opening a socket.
# Forcing IPv4 makes the connection to the LLM and jobs APIs reliable.
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_only(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_only


@lru_cache(maxsize=4)
def _model(provider: str, name: str):
    # timeout + max_retries: a dead connection fails in seconds instead of hanging.
    # temperature is not passed: Claude Sonnet 5.5 rejects non-default values and
    # recent Gemini models ignore it.
    return init_chat_model(name, model_provider=provider, timeout=40, max_retries=1)


def get_llm():
    return _model(config.LLM_PROVIDER, config.LLM_MODEL)


def get_tool_model():
    """Chat model with the jobs API bound as a tool; the model decides how to call it."""
    return get_llm().bind_tools([search_jobs])


def call_structured(schema: type[T], messages: list[BaseMessage]) -> T:
    """Invoke the model so it must answer in `schema` (Pydantic), never free text.

    Reliability layers: (1) provider-native structured output, (2) up to 3 attempts when
    the output is malformed/invalid, (3) optional fallback model from env.
    """
    primary = get_llm().with_structured_output(schema).with_retry(stop_after_attempt=3)
    if config.LLM_FALLBACK_MODEL:
        fb_provider = config.LLM_FALLBACK_PROVIDER or config.LLM_PROVIDER
        fallback = _model(fb_provider, config.LLM_FALLBACK_MODEL).with_structured_output(schema).with_retry(
            stop_after_attempt=2
        )
        primary = primary.with_fallbacks([fallback])
    result = primary.invoke(messages)
    if isinstance(result, dict):  # some providers return dicts
        result = schema.model_validate(result)
    return result
