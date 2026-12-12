import httpx
import pytest
from langchain_core.tools import ToolException

from scout import config
from scout.providers import adzuna, cleanjobdata
from scout.providers.base import strip_html
from scout import stats as st


def _jobs(n, start=0):
    return [{"id": i, "title": f"Data Analyst {i}", "company": {"name": f"C{i}"}, "description": "<p>SQL &amp; <b>Python</b></p>",
             "published": "2026-12-01T00:00:00Z", "salary_min": 50, "salary_max": 60, "salary_currency": "USD",
             "locations": [{"is_primary": True, "display_label": "Austin, TX, US"}]} for i in range(start, start + n)]


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(config, "CLEANJOBDATA_API_KEY", "k")
    monkeypatch.setattr("time.sleep", lambda *_: None)
    cleanjobdata._GEO_CACHE.clear()
    return cleanjobdata.CleanJobDataProvider()


def test_normalise_strips_html_and_maps_fields():
    p = cleanjobdata.normalise(_jobs(1)[0], "us")
    assert p["description"] == "SQL & Python" and p["company"] == "C0" and p["location"] == "Austin, TX, US"
    assert p["salary_currency"] == "USD" and p["salary_is_predicted"] is False


def test_strip_html():
    assert strip_html("<div>a&nbsp;b</div><br>c") == "a b c"


def test_follows_cursor_until_pages_or_end(provider, monkeypatch):
    calls = []

    def fake(url, params, headers=None):
        calls.append((url, dict(params), headers))
        if url.endswith("/geo/suggest"):
            return httpx.Response(200, json=[{"kind": "state", "name": "Texas", "display_label": "Texas, US", "state_id": 5, "country_code": "US"}])
        cur = params.get("cursor")
        data, nxt = (_jobs(20), "c2") if not cur else (_jobs(20, 20), "c3") if cur == "c2" else (_jobs(5, 40), None)
        return httpx.Response(200, json={"data": data, "pagination": {"next_page": nxt}})

    monkeypatch.setattr("scout.http.http_get", fake)
    res = provider.search("data analyst", "Texas", "us", pages=5, max_days_old=30)
    assert len(res.postings) == 45 and res.pages_fetched == 3          # stopped when the cursor ran out
    jobs_calls = [c for c in calls if c[0].endswith("/jobs")]
    assert jobs_calls[0][1]["state_id"] == 5 and jobs_calls[0][1]["max_age"] == "30d" and jobs_calls[0][1]["extra_fields"] == "description"
    assert jobs_calls[1][1]["cursor"] == "c2" and jobs_calls[0][2]["Authorization"] == "Bearer k"
    assert res.scope.startswith("state") and not res.scope_degraded


def test_geo_prefers_requested_country(provider, monkeypatch):
    def fake(url, params, headers=None):
        return httpx.Response(200, json=[
            {"kind": "city", "name": "Delhi", "display_label": "Delhi, US", "city_id": 1, "country_code": "US"},
            {"kind": "city", "name": "Delhi", "display_label": "Delhi, India", "city_id": 2, "country_code": "IN"}])
    monkeypatch.setattr("scout.http.http_get", fake)
    filt, scope, degraded = provider._resolve_location("Delhi", "IN")
    assert filt == {"city_id": 2} and not degraded


def test_page_failure_after_success_keeps_partial_results(provider, monkeypatch):
    state = {"n": 0}

    def fake(url, params, headers=None):
        if url.endswith("/geo/suggest"):
            return httpx.Response(200, json=[])
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(200, json={"data": _jobs(20), "pagination": {"next_page": "c2"}})
        return httpx.Response(500, text="boom")

    monkeypatch.setattr("scout.http.http_get", fake)
    res = provider.search("x", "", "us", pages=3, max_days_old=None)
    assert len(res.postings) == 20 and any("stopped after 1 page" in n for n in res.notes)


def test_auth_failure_is_a_clear_tool_error(provider, monkeypatch):
    monkeypatch.setattr("scout.http.http_get", lambda *a, **k: httpx.Response(401, text="no"))
    with pytest.raises(ToolException, match="credentials"):
        provider.search("x", "", "us", pages=1, max_days_old=None)


def test_other_currency_salaries_are_excluded_not_mixed():
    posts = [{"salary_min": 100000, "salary_max": 120000, "salary_currency": "USD"}] * 5 + [
        {"salary_min": 90000, "salary_max": 110000, "salary_currency": "EUR"}]
    s = st.salary_summary(posts, "USD")
    assert s["disclosed"]["n"] == 5 and s["other_currency_excluded"] == 1


def test_adzuna_provider_still_works(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "a")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "b")
    rows = [{"id": str(i), "title": "Data Analyst", "company": {"display_name": f"C{i}"}, "description": "x",
             "salary_min": 1, "salary_is_predicted": "1"} for i in range(50)]
    monkeypatch.setattr("scout.http.http_get", lambda url, params, headers=None: httpx.Response(200, json={"count": 50, "results": rows if url.endswith("/1") else []}))
    res = adzuna.AdzunaProvider().search("data analyst", "Pune", "in", pages=3, max_days_old=None)
    assert len(res.postings) == 50 and res.postings[0]["salary_is_predicted"] is True and res.pages_fetched == 2
