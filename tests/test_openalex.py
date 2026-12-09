"""Tests for the OpenAlex client; all HTTP goes through a fake session."""

from __future__ import annotations

import pytest
import requests

from clinical_trials.ingest import http, openalex


@pytest.fixture(autouse=True)
def _no_project_env(monkeypatch, tmp_path):
    """Never read the real project .env in tests."""
    monkeypatch.setattr(openalex, "ENV_FILE", tmp_path / "absent.env")
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}
        self.error_suffix = ""

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}{self.error_suffix}")


class FakeSession:
    """Answers each call from `handler(params)` or from a queue, and records calls."""

    def __init__(self, handler=None, queue=None):
        self.handler = handler
        self.queue = list(queue or [])
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": headers})
        if self.queue:
            item = self.queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return FakeResponse(200, {"results": self.handler(params)})


def work(pmid, wid="W1", year=2020, cited=5, wtype="article"):
    return {
        "id": f"https://openalex.org/{wid}",
        "ids": {"pmid": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}"},
        "publication_year": year,
        "cited_by_count": cited,
        "type": wtype,
    }


def echo_all(params):
    pmids = params["filter"].removeprefix("pmid:").split("|")
    return [work(p, wid=f"W{p}") for p in pmids]


def test_batches_pmids():
    session = FakeSession(echo_all)
    df = openalex.fetch_works([str(i) for i in range(1000, 1120)], session=session, batch=50)
    assert len(session.calls) == 3
    sizes = [len(c["params"]["filter"].removeprefix("pmid:").split("|")) for c in session.calls]
    assert sizes == [50, 50, 20]
    assert len(df) == 120
    params = session.calls[0]["params"]
    assert params["select"] == "id,ids,publication_year,cited_by_count,type"
    assert params["per-page"] == 200
    assert params["mailto"] == "clinical-trials-analytics@users.noreply.github.com"


def test_maps_pmid_from_ids_field():
    session = FakeSession(
        lambda p: [work("31978945", wid="W42", year=2019, cited=7, wtype="review")]
    )
    df = openalex.fetch_works(["31978945"], session=session)
    assert list(df.columns) == [
        "pmid",
        "openalex_id",
        "publication_year",
        "cited_by_count",
        "work_type",
    ]
    row = df.iloc[0]
    assert row["pmid"] == "31978945"
    assert row["openalex_id"] == "W42"
    assert (row["publication_year"], row["cited_by_count"], row["work_type"]) == (2019, 7, "review")


def test_unknown_pmid_absent_not_error():
    session = FakeSession(lambda p: [work("1")])
    df = openalex.fetch_works(["1", "999"], session=session)
    assert df["pmid"].tolist() == ["1"]


def test_empty_input_makes_no_requests():
    session = FakeSession(echo_all)
    df = openalex.fetch_works([], session=session)
    assert df.empty and session.calls == []
    assert "pmid" in df.columns


def test_duplicate_and_blank_pmids_are_deduplicated():
    session = FakeSession(echo_all)
    openalex.fetch_works(["5", "5", "", "6"], session=session)
    assert session.calls[0]["params"]["filter"] == "pmid:5|6"


def test_retries_on_429_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(http.time, "sleep", sleeps.append)
    session = FakeSession(queue=[FakeResponse(429), FakeResponse(200, {"results": [work("1")]})])
    df = openalex.fetch_works(["1"], session=session)
    assert len(df) == 1 and sleeps == [1]


def test_client_error_raises_immediately(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    session = FakeSession(queue=[FakeResponse(400)])
    with pytest.raises(requests.HTTPError):
        openalex.fetch_works(["1"], session=session)
    assert len(session.calls) == 1


# --- budget, api key, cache -------------------------------------------------------------


def test_default_batch_is_100():
    session = FakeSession(echo_all)
    openalex.fetch_works([str(i) for i in range(1, 251)], session=session)
    sizes = [len(c["params"]["filter"].removeprefix("pmid:").split("|")) for c in session.calls]
    assert sizes == [100, 100, 50]


def test_api_key_sent_only_when_env_set(monkeypatch, capsys):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    s1 = FakeSession(echo_all)
    openalex.fetch_works(["1"], session=s1)
    assert "api_key" not in s1.calls[0]["params"]

    monkeypatch.setenv("OPENALEX_API_KEY", "sekret-123")
    s2 = FakeSession(echo_all)
    openalex.fetch_works(["1"], session=s2)
    assert s2.calls[0]["params"]["api_key"] == "sekret-123"
    out = capsys.readouterr()
    assert "sekret-123" not in out.out + out.err


def test_api_key_never_printed_by_cached_fetch(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("OPENALEX_API_KEY", "sekret-123")
    openalex.fetch_works_cached(["1"], tmp_path, session=FakeSession(echo_all))
    out = capsys.readouterr()
    assert "sekret-123" not in out.out + out.err


def budget_response(reset="81649"):
    return FakeResponse(
        429,
        {"error": "Rate limit exceeded", "message": "Insufficient budget"},
        {"Retry-After": reset, "X-RateLimit-Reset": reset},
    )


def test_long_retry_after_raises_budget_exhausted_without_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(http.time, "sleep", sleeps.append)
    session = FakeSession(queue=[budget_response()])
    with pytest.raises(openalex.OpenAlexBudgetExhausted) as exc:
        openalex.fetch_works(["1"], session=session)
    assert exc.value.reset_seconds == 81649
    assert sleeps == [] and len(session.calls) == 1


def test_insufficient_budget_body_without_header_raises(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda s: pytest.fail("slept"))
    session = FakeSession(
        queue=[
            FakeResponse(429, {"error": "Rate limit exceeded", "message": "Insufficient budget"})
        ]
    )
    with pytest.raises(openalex.OpenAlexBudgetExhausted):
        openalex.fetch_works(["1"], session=session)


def test_short_retry_after_sleeps_that_long_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(http.time, "sleep", sleeps.append)
    session = FakeSession(
        queue=[
            FakeResponse(429, {}, {"Retry-After": "7"}),
            FakeResponse(200, {"results": [work("1")]}),
        ]
    )
    df = openalex.fetch_works(["1"], session=session)
    assert len(df) == 1 and sleeps == [7.0]


def test_cache_resume_skips_resolved_and_not_found(tmp_path):
    handler = lambda p: [w for w in echo_all(p) if not w["id"].endswith("W3")]
    s1 = FakeSession(handler)
    df1 = openalex.fetch_works_cached(["1", "2", "3"], tmp_path, session=s1, batch=100)
    assert sorted(df1["pmid"]) == ["1", "2"]  # 3 not found
    s2 = FakeSession(echo_all)
    df2 = openalex.fetch_works_cached(["1", "2", "3", "4"], tmp_path, session=s2, batch=100)
    assert [c["params"]["filter"] for c in s2.calls] == ["pmid:4"]
    assert sorted(df2["pmid"]) == ["1", "2", "4"]
    s3 = FakeSession(echo_all)
    df3 = openalex.fetch_works_cached(["1", "2", "3", "4"], tmp_path, session=s3)
    assert s3.calls == [] and sorted(df3["pmid"]) == ["1", "2", "4"]
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".*.tmp"))


def test_budget_exhaustion_returns_partial_and_reports(tmp_path, capsys):
    session = FakeSession(
        queue=[FakeResponse(200, {"results": [work("1"), work("2")]}), budget_response("5000")]
    )
    df = openalex.fetch_works_cached(["1", "2", "3", "4"], tmp_path, session=session, batch=2)
    assert sorted(df["pmid"]) == ["1", "2"]
    err = capsys.readouterr().err
    assert "requested=4" in err and "resolved=2" in err and "remaining=2" in err
    assert "5000" in err
    # a later run only asks for the remainder
    s2 = FakeSession(echo_all)
    df2 = openalex.fetch_works_cached(["1", "2", "3", "4"], tmp_path, session=s2, batch=2)
    assert [c["params"]["filter"] for c in s2.calls] == ["pmid:3|4"]
    assert sorted(df2["pmid"]) == ["1", "2", "3", "4"]


def test_dtypes_stable_on_empty_and_nulls(tmp_path):
    expected = {
        "pmid": "object",
        "openalex_id": "object",
        "publication_year": "Int64",
        "cited_by_count": "Int64",
        "work_type": "object",
    }
    empty = openalex.fetch_works([], session=FakeSession(echo_all))
    assert {c: str(t) for c, t in empty.dtypes.items()} == expected
    assert list(empty.columns) == openalex.COLUMNS

    w = work("1")
    w["publication_year"] = None
    w["cited_by_count"] = None
    w["type"] = None
    nulls = openalex.fetch_works_cached(["1"], tmp_path, session=FakeSession(lambda p: [w]))
    assert {c: str(t) for c, t in nulls.dtypes.items()} == expected
    assert nulls["publication_year"].isna().all()
    none_cached = openalex.fetch_works_cached(
        ["9"], tmp_path / "x", session=FakeSession(lambda p: [])
    )
    assert {c: str(t) for c, t in none_cached.dtypes.items()} == expected


# --- review fixes -----------------------------------------------------------------------


def _formatted(exc):
    import traceback

    return "".join(traceback.format_exception(exc)) + str(exc)


def test_http_error_message_does_not_leak_key(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "sekret-123")
    resp = FakeResponse(403)
    resp.error_suffix = " for url: https://api.openalex.org/works?filter=pmid:1&api_key=sekret-123"
    with pytest.raises(requests.RequestException) as exc:
        openalex.fetch_works(["1"], session=FakeSession(queue=[resp]))
    assert "sekret-123" not in _formatted(exc.value)
    assert "api_key=***" in str(exc.value)


def test_connection_error_does_not_leak_key(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "sekret-123")
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    err = requests.ConnectionError("MaxRetryError: /works?api_key=sekret-123&x=1 (sekret-123)")
    session = FakeSession(queue=[err] * 7)
    with pytest.raises(requests.RequestException) as exc:
        openalex.fetch_works(["1"], session=session)
    assert "sekret-123" not in _formatted(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__ is False
    assert exc.value.__context__ is None


def test_cached_fetch_stops_cleanly_on_request_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENALEX_API_KEY", "sekret-123")
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    err = requests.ConnectionError("boom api_key=sekret-123")
    session = FakeSession(queue=[FakeResponse(200, {"results": [work("1")]})] + [err] * 7)
    df = openalex.fetch_works_cached(["1", "2"], tmp_path, session=session, batch=1)
    assert df["pmid"].tolist() == ["1"]
    out = capsys.readouterr().err
    assert "remaining=1" in out and "sekret-123" not in out


def test_rate_limit_reset_header_alone_does_not_mean_exhausted(monkeypatch):
    sleeps = []
    monkeypatch.setattr(http.time, "sleep", sleeps.append)
    session = FakeSession(
        queue=[
            FakeResponse(429, {}, {"X-RateLimit-Reset": "81649"}),
            FakeResponse(200, {"results": [work("1")]}),
        ]
    )
    assert len(openalex.fetch_works(["1"], session=session)) == 1
    assert sleeps == [1]


def test_reported_reset_ignores_implausible_header(tmp_path, capsys):
    resp = FakeResponse(429, {"message": "Insufficient budget"}, {"X-RateLimit-Reset": "999999999"})
    openalex.fetch_works_cached(["1"], tmp_path, session=FakeSession(queue=[resp]))
    assert "resets in" not in capsys.readouterr().err


def test_api_key_read_from_env_file(monkeypatch, tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text("# c\nOTHER=1\nOPENALEX_API_KEY='from-file-9'\n")
    monkeypatch.setattr(openalex, "ENV_FILE", env)
    session = FakeSession(echo_all)
    openalex.fetch_works(["1"], session=session)
    assert session.calls[0]["params"]["api_key"] == "from-file-9"
    out = capsys.readouterr()
    assert "from-file-9" not in out.out + out.err
    monkeypatch.setenv("OPENALEX_API_KEY", "env-wins")  # env var has priority
    s2 = FakeSession(echo_all)
    openalex.fetch_works(["1"], session=s2)
    assert s2.calls[0]["params"]["api_key"] == "env-wins"


def test_corrupt_cache_file_is_skipped_and_refetched(tmp_path, capsys):
    (tmp_path / "batch_bad.json").write_text("")
    (tmp_path / "batch_bad2.json").write_text('{"nope": 1}')
    session = FakeSession(echo_all)
    df = openalex.fetch_works_cached(["1"], tmp_path, session=session)
    assert df["pmid"].tolist() == ["1"] and len(session.calls) == 1
    assert "skipping unreadable" in capsys.readouterr().err
