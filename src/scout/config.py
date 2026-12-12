"""Central configuration. All tunables are env-driven so behaviour is explainable
and changeable without touching code."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
LLM_FALLBACK_PROVIDER = os.getenv("LLM_FALLBACK_PROVIDER", "")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "")

# Jobs data provider: "cleanjobdata" (free trial, no card) or "adzuna" (needs a paid-plan activation).
JOBS_PROVIDER = os.getenv("JOBS_PROVIDER", "cleanjobdata").lower()
CLEANJOBDATA_API_KEY = os.getenv("CLEANJOBDATA_API_KEY", "")
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")

MIN_RELEVANT_POSTINGS = _int("MIN_RELEVANT_POSTINGS", 15)
MAX_BROADEN_RETRIES = _int("MAX_BROADEN_RETRIES", 2)  # spec: at most twice
MAX_CLARIFY_ROUNDS = _int("MAX_CLARIFY_ROUNDS", 2)
BATCH_SIZE = _int("BATCH_SIZE", 40)
MAX_POSTINGS_ANALYSED = _int("MAX_POSTINGS_ANALYSED", 400)
MAX_TOOL_STEPS = _int("MAX_TOOL_STEPS", 8)  # cap on model<->tool round trips per fetch

# Supported markets (lowercase ISO-2) -> default currency of that market.
COUNTRY_CURRENCY: dict[str, str] = {
    "us": "USD", "gb": "GBP", "in": "INR", "au": "AUD", "ca": "CAD",
    "de": "EUR", "fr": "EUR", "it": "EUR", "nl": "EUR", "nz": "NZD",
    "pl": "PLN", "ru": "RUB", "sg": "SGD", "za": "ZAR", "br": "BRL",
    "at": "EUR", "mx": "MXN", "es": "EUR", "ch": "CHF",
    "ie": "EUR", "be": "EUR", "pt": "EUR", "se": "SEK", "ae": "AED", "ph": "PHP", "my": "MYR", "jp": "JPY",
}
