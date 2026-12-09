"""Tests for the ClinicalTrials.gov client; all HTTP goes through a fake session."""

from __future__ import annotations

import gzip
import json

import pytest
import requests

from clinical_trials.ingest import ctgov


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
    """Serves queued responses in order and records every call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": headers})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def page(ids, token=None):
    body = {"studies": [{"id": i} for i in ids]}
    if token:
        body["nextPageToken"] = token
    return FakeResponse(200, body)


def test_iter_pages_follows_next_page_token():
    session = FakeSession([page(["a", "b"], "t1"), page(["c", "d"], "t2"), page(["e", "f"])])
    pages = list(ctgov.iter_pages(session, page_size=2))
    assert sum(len(studies) for studies, _ in pages) == 6
    assert [token for _, token in pages] == ["t1", "t2", None]
    assert [c["params"].get("pageToken") for c in session.calls] == [None, "t1", "t2"]
    assert session.calls[0]["params"]["countTotal"] == "true"
    assert all("countTotal" not in c["params"] for c in session.calls[1:])
    assert session.calls[0]["headers"]["User-Agent"] == "clinical-trials-analytics/0.1"


def test_retries_on_429_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(ctgov.time, "sleep", sleeps.append)
    session = FakeSession([FakeResponse(429), FakeResponse(503), page(["a"])])
    pages = list(ctgov.iter_pages(session))
    assert len(pages) == 1 and len(pages[0][0]) == 1
    assert sleeps == [1, 2]


def test_retries_on_connection_error_then_gives_up(monkeypatch):
    monkeypatch.setattr(ctgov.time, "sleep", lambda s: None)
    session = FakeSession([requests.ConnectionError("boom")] * 7)
    with pytest.raises(requests.ConnectionError):
        list(ctgov.iter_pages(session))
    assert len(session.calls) == 7  # first attempt + 6 retries


def test_download_resumes_from_state(tmp_path):
    for n in (1, 2):
        (tmp_path / f"page_{n:05d}.jsonl.gz").write_bytes(b"keep")
    (tmp_path / "_state.json").write_text(
        json.dumps({"next_token": "t2", "pages": 2, "studies": 4})
    )
    session = FakeSession([page(["e", "f"])])
    total = ctgov.download_snapshot(tmp_path, session=session)
    assert session.calls[0]["params"]["pageToken"] == "t2"
    assert (tmp_path / "page_00001.jsonl.gz").read_bytes() == b"keep"
    assert (tmp_path / "page_00002.jsonl.gz").read_bytes() == b"keep"
    with gzip.open(tmp_path / "page_00003.jsonl.gz", "rt") as fh:
        assert [json.loads(line)["id"] for line in fh] == ["e", "f"]
    assert total == 6


def test_download_writes_pages_and_state(tmp_path):
    session = FakeSession([page(["a", "b"], "t1"), page(["c"])])
    assert ctgov.download_snapshot(tmp_path, session=session) == 3
    state = json.loads((tmp_path / "_state.json").read_text())
    assert state["next_token"] is None and state["pages"] == 2
    assert (tmp_path / "page_00001.jsonl.gz").exists()
    # a finished download makes no further requests
    again = FakeSession([])
    assert ctgov.download_snapshot(tmp_path, session=again) == 3
    assert again.calls == []


def test_since_adds_last_update_filter():
    session = FakeSession([page(["a"])])
    list(ctgov.iter_pages(session, since="2026-12-01"))
    assert (
        "AREA[LastUpdatePostDate]RANGE[2026-12-01,MAX]"
        in session.calls[0]["params"]["filter.advanced"]
    )


def test_non_retryable_404_raises_without_retry(monkeypatch):
    sleeps = []
    monkeypatch.setattr(ctgov.time, "sleep", sleeps.append)
    session = FakeSession([FakeResponse(404)])
    with pytest.raises(requests.HTTPError):
        list(ctgov.iter_pages(session))
    assert len(session.calls) == 1 and sleeps == []


def test_persistent_503_raises_after_seven_calls(monkeypatch):
    monkeypatch.setattr(ctgov.time, "sleep", lambda s: None)
    session = FakeSession([FakeResponse(503)] * 7)
    with pytest.raises(requests.HTTPError):
        list(ctgov.iter_pages(session))
    assert len(session.calls) == 7


def test_retries_on_timeout(monkeypatch):
    monkeypatch.setattr(ctgov.time, "sleep", lambda s: None)
    session = FakeSession([requests.ReadTimeout("slow"), page(["a"])])
    pages = list(ctgov.iter_pages(session))
    assert len(pages) == 1 and len(session.calls) == 2


def test_resume_with_different_since_raises(tmp_path):
    session = FakeSession([page(["a"], "t1")])
    with pytest.raises(requests.HTTPError):
        ctgov.download_snapshot(
            tmp_path, since="2026-12-01", session=FakeSession([FakeResponse(404)])
        )
    # first page succeeds, then the run is interrupted by a failure
    session = FakeSession([page(["a"], "t1"), FakeResponse(404)])
    with pytest.raises(requests.HTTPError):
        ctgov.download_snapshot(tmp_path, since="2026-12-01", session=session)
    with pytest.raises(ValueError, match="since"):
        ctgov.download_snapshot(tmp_path, since="2026-11-01", session=FakeSession([]))
    state = json.loads((tmp_path / "_state.json").read_text())
    assert state["since"] == "2026-12-01" and not list(tmp_path.glob("*.tmp"))
