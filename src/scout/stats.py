"""Every number in the brief is computed here, in plain deterministic Python.

The LLM's job is to *read* postings (skill extraction) and *write* prose; it is never
trusted to count, average or take a median. That is what makes "every number traces back
to real postings" true and testable (see tests/test_stats.py).
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Iterable

from . import config

# --------------------------------------------------------------------------- relevance
_SENIORITY_WORDS = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate", "ii", "iii", "iv", "i", "intern", "trainee"}
_STOP = {"the", "a", "an", "and", "of", "for", "to", "in", "at", "with"}


def _tokens(text: str) -> set[str]:
    out = set()
    for t in re.findall(r"[a-z0-9+#.]+", text.lower()):
        t = t.strip(".")
        if t in _SENIORITY_WORDS or t in _STOP or not t:
            continue
        out.add(t[:-1] if len(t) > 3 and t.endswith("s") else t)
    return out


def is_relevant_title(title: str, variants: Iterable[str]) -> bool:
    """Cheap pre-filter used for the 'enough postings?' routing decision.
    A posting counts if every content word of some title variant appears in its title,
    or the whole strings are very similar. The LLM does a finer relevance pass later."""
    t_tokens = _tokens(title)
    for v in variants:
        v_tokens = _tokens(v)
        if v_tokens and v_tokens <= t_tokens:
            return True
        if SequenceMatcher(None, title.lower(), v.lower()).ratio() >= 0.8:
            return True
    return False


# --------------------------------------------------------------------------- skills
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "java script": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "python3": "Python", "python 3": "Python", "py": "Python",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "structured query language": "SQL", "sql": "SQL", "t-sql": "SQL", "tsql": "SQL",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "golang": "Go",
    "c sharp": "C#", "csharp": "C#", "c#": "C#",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "ci cd": "CI/CD",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "scikit-learn": "scikit-learn",
    "ms office": "Microsoft Office", "microsoft office": "Microsoft Office", "ms-office": "Microsoft Office",
    "mongo": "MongoDB", "mongodb": "MongoDB", "mongo db": "MongoDB",
    "tensorflow": "TensorFlow", "pytorch": "PyTorch",
    "gen ai": "Generative AI", "genai": "Generative AI", "generative ai": "Generative AI",
}

# Used only if the LLM extraction fails for a batch (graceful degradation).
FALLBACK_LEXICON = [
    "Python", "SQL", "Excel", "Power BI", "Tableau", "Java", "JavaScript", "TypeScript", "React", "Node.js",
    "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Git", "Pandas", "NumPy", "Machine Learning", "Spark",
    "Snowflake", "Looker", "Statistics", "ETL", "PostgreSQL", "MySQL", "MongoDB", "C++", "C#", ".NET",
    "Scala", "Terraform", "CI/CD", "Jira", "Salesforce", "SAP", "Hadoop", "Airflow", "dbt", "Kafka",
]


def canonical_skill(raw: str) -> str:
    """Merge spelling variants ('Postgres' == 'PostgreSQL'). Unknown skills keep a tidy form."""
    s = re.sub(r"\s+", " ", raw.strip().strip(".,;:"))
    key = s.lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    return s if (s != s.lower() or len(s) <= 3) else s.title()


def fallback_skills(description: str) -> list[str]:
    found = []
    for skill in FALLBACK_LEXICON:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(skill) + r"(?![A-Za-z0-9])"
        if re.search(pattern, description, flags=re.IGNORECASE):
            found.append(skill)
    return found


def skills_summary(per_posting_skills: dict[str, list[str]], top_n: int = 15) -> dict[str, Any]:
    """Count each skill ONCE per posting, after merging variants."""
    counter: Counter[str] = Counter()
    for skills in per_posting_skills.values():
        counter.update({canonical_skill(s) for s in skills if s.strip()})
    n = len(per_posting_skills)
    return {
        "n_postings": n,
        "top": [
            {"skill": s, "postings": c, "share": round(c / n, 3) if n else 0.0}
            for s, c in counter.most_common(top_n)
        ],
    }


# --------------------------------------------------------------------------- salary
HOURS_PER_YEAR = 2080
# Below this value a figure is assumed to be an hourly rate rather than an annual salary.
HOURLY_BELOW = {"INR": 5000, "RUB": 3000, "MXN": 1500, "ZAR": 1500, "BRL": 600, "PLN": 400}
DEFAULT_HOURLY_BELOW = 300


def to_annual(lo: float | None, hi: float | None, currency: str) -> tuple[float | None, bool]:
    """Return (annual midpoint, was_hourly). Midpoint of the advertised range."""
    vals = [v for v in (lo, hi) if v]
    if not vals:
        return None, False
    mid = sum(vals) / len(vals)
    if mid < HOURLY_BELOW.get(currency, DEFAULT_HOURLY_BELOW):
        return mid * HOURS_PER_YEAR, True
    return mid, False


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, med, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, med, q3


def _trim_outliers(values: list[float]) -> tuple[list[float], int]:
    """Drop values beyond 3x IQR fences (typos, monthly-vs-annual slips). Needs >= 8 points."""
    if len(values) < 8:
        return values, 0
    q1, _, q3 = _quartiles(values)
    iqr = q3 - q1
    lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
    kept = [v for v in values if lo <= v <= hi]
    return kept, len(values) - len(kept)


def _pay_block(annuals: list[float]) -> dict[str, Any]:
    annuals, dropped = _trim_outliers(sorted(annuals))
    if not annuals:
        return {"n": 0}
    q1, med, q3 = _quartiles(annuals)
    return {
        "n": len(annuals),
        "median": round(med), "p25": round(q1), "p75": round(q3),
        "min": round(annuals[0]), "max": round(annuals[-1]),
        "relative_spread": round((q3 - q1) / med, 3) if med else None,
        "outliers_dropped": dropped,
    }


def salary_summary(postings: list[dict[str, Any]], currency: str) -> dict[str, Any]:
    """Pay stats in ONE currency and period (annual).

    Primary figures use only *disclosed* pay. Adzuna marks model-estimated salaries
    `salary_is_predicted`; those are reported separately and never mixed in silently.
    """
    disclosed, predicted, hourly, other_currency = [], [], 0, 0
    for p in postings:
        posting_cur = (p.get("salary_currency") or "").upper()
        if posting_cur and posting_cur != currency and (p.get("salary_min") or p.get("salary_max")):
            other_currency += 1          # never mix currencies; no FX conversion is done
            continue
        annual, was_hourly = to_annual(p.get("salary_min"), p.get("salary_max"), currency)
        if annual is None:
            continue
        hourly += was_hourly
        (predicted if p.get("salary_is_predicted") else disclosed).append(annual)
    n = len(postings)
    return {
        "currency": currency,
        "period": "year",
        "n_postings": n,
        "disclosure_share": round(len(disclosed) / n, 3) if n else 0.0,
        "predicted_share": round(len(predicted) / n, 3) if n else 0.0,
        "disclosed": _pay_block(disclosed),
        "including_predicted": _pay_block(disclosed + predicted),
        "converted_from_hourly": hourly,
        "other_currency_excluded": other_currency,
    }


# --------------------------------------------------------------------------- demand
def _age_days(created: str, now: datetime) -> float | None:
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max((now - dt).total_seconds() / 86400, 0.0)


def demand_summary(postings: list[dict[str, Any]], now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p.get("created", ""), now) for p in postings) if a is not None]
    employers = Counter(p["company"] for p in postings if p.get("company"))
    n = len(postings)
    top5 = employers.most_common(5)
    return {
        "n_postings": n,
        "unique_employers": len(employers),
        "top_employers": [{"employer": e, "postings": c} for e, c in top5],
        "top5_employer_share": round(sum(c for _, c in top5) / n, 3) if n else 0.0,
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "share_posted_last_14d": round(sum(a <= 14 for a in ages) / len(ages), 3) if ages else None,
        "age_known_for": len(ages),
    }


# --------------------------------------------------------------------------- confidence
HIGH_MIN_N = 30
MEDIUM_MIN_N = 10
MAX_RELATIVE_SPREAD = 0.6


def confidence_for(n: int, relative_spread: float | None = None) -> str:
    """Confidence tag thresholds (justified in README):

    * High   : >= 30 postings behind the finding (a 30-sample is the classic point where a
               median/proportion stops swinging on one or two postings).
    * Medium : 10-29 postings.
    * Low    : < 10 postings. Directional only.
    A finding about pay is downgraded one level if the middle-50% band is wider than 60% of
    the median (mixed evidence: probably several seniority levels mashed together).
    """
    level = 2 if n >= HIGH_MIN_N else 1 if n >= MEDIUM_MIN_N else 0
    if relative_spread is not None and relative_spread > MAX_RELATIVE_SPREAD:
        level = max(level - 1, 0)
    return ["Low", "Medium", "High"][level]
