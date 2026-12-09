"""Tests for the OpenAlex client; all HTTP goes through a fake session."""

from __future__ import annotations

import pytest
import requests

from clinical_trials.ingest import http, openalex


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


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
