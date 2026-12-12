from datetime import datetime, timezone

from scout import stats as st
from scout.tools import dedupe_postings


def test_skill_variants_merge_and_count_once_per_posting():
    per = {"a": ["Postgres", "PostgreSQL", "SQL"], "b": ["postgresql", "Tableau"], "c": ["Excel"]}
    top = {t["skill"]: t["postings"] for t in st.skills_summary(per)["top"]}
    assert top["PostgreSQL"] == 2          # a (twice in one posting) + b
    assert top["SQL"] == 1


def test_hourly_converted_and_annual_untouched():
    assert st.to_annual(40, 60, "USD") == (104000.0, True)
    assert st.to_annual(900000, 1100000, "INR") == (1000000.0, False)
    assert st.to_annual(None, None, "USD") == (None, False)


def test_salary_summary_excludes_predicted_from_disclosed():
    posts = [{"salary_min": 100000, "salary_max": 120000, "salary_is_predicted": False}] * 4 + [
        {"salary_min": 50000, "salary_max": 60000, "salary_is_predicted": True},
        {"salary_min": None, "salary_max": None, "salary_is_predicted": False},
    ]
    s = st.salary_summary(posts, "USD")
    assert s["disclosed"]["n"] == 4 and s["disclosed"]["median"] == 110000
    assert s["disclosure_share"] == round(4 / 6, 3)
    assert s["including_predicted"]["n"] == 5


def test_salary_with_no_pay_does_not_crash():
    s = st.salary_summary([{"salary_min": None, "salary_max": None}], "USD")
    assert s["disclosed"] == {"n": 0} and s["disclosure_share"] == 0.0


def test_outlier_trimmed_only_with_enough_points():
    vals = [100.0] * 9 + [100000.0]
    kept, dropped = st._trim_outliers(vals)
    assert dropped == 1 and len(kept) == 9
    assert st._trim_outliers([1.0, 1000.0])[1] == 0


def test_title_relevance():
    assert st.is_relevant_title("Sr. Analyst, Data Insights", ["Data Analyst"])
    assert not st.is_relevant_title("Account Executive", ["Data Analyst"])


def test_dedupe_by_id_and_fingerprint():
    p = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Pune"}
    out = dedupe_postings([p, dict(p), {**p, "id": "2"}, {**p, "id": "3", "company": "Other"}])
    assert [x["id"] for x in out] == ["1", "3"]


def test_demand_summary():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    posts = [{"company": "A", "created": "2026-12-10T00:00:00Z"}, {"company": "A", "created": "2026-10-01T00:00:00Z"}, {"company": "B", "created": "bad"}]
    d = st.demand_summary(posts, now)
    assert d["top_employers"][0] == {"employer": "A", "postings": 2}
    assert d["age_known_for"] == 2 and d["share_posted_last_14d"] == 0.5


def test_confidence_thresholds():
    assert st.confidence_for(45) == "High" and st.confidence_for(12) == "Medium" and st.confidence_for(3) == "Low"
    assert st.confidence_for(45, relative_spread=0.9) == "Medium"   # wide pay spread downgrades
