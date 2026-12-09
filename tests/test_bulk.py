"""Tests for importing a snapshot from the registry's bulk zip archive (no network)."""

from __future__ import annotations

import gzip
import json
import zipfile

import pytest

from clinical_trials.config import FIXTURES_DIR
from clinical_trials.ingest import bulk, flatten

KEEP_MODULES = {
    "identificationModule",
    "statusModule",
    "sponsorCollaboratorsModule",
    "designModule",
    "armsInterventionsModule",
    "conditionsModule",
    "contactsLocationsModule",
    "referencesModule",
}


def fixture_records(n=3):
    with gzip.open(FIXTURES_DIR / "ctgov_sample.jsonl.gz", "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh][:n]


def restricted(rec):
    out = {
        "protocolSection": {k: v for k, v in rec["protocolSection"].items() if k in KEEP_MODULES},
        "hasResults": rec.get("hasResults", False),
    }
    cbm = rec.get("derivedSection", {}).get("conditionBrowseModule")
    if cbm is not None:
        out["derivedSection"] = {"conditionBrowseModule": cbm}
    return out


def make_zip(tmp_path):
    recs = fixture_records()
    noisy = json.loads(json.dumps(recs[0]))
    noisy["resultsSection"] = {"participantFlowModule": {"x": 1}}
    noisy["protocolSection"]["outcomesModule"] = {"primaryOutcomes": []}
    noisy.setdefault("derivedSection", {})["miscInfoModule"] = {"a": 1}
    members = [noisy, *recs[1:]]
    path = tmp_path / "ctg.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("dir/", "")
        zf.writestr("readme.txt", "not json")
        for rec in members:
            nct = rec["protocolSection"]["identificationModule"]["nctId"]
            zf.writestr(f"{nct[-2:]}/{nct}.json", json.dumps(rec))
    return path, recs


def read_pages(out):
    rows = []
    for p in sorted(out.glob("page_*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh]
    return rows


def test_import_bulk_zip_pages_state_and_flatten(tmp_path):
    zpath, recs = make_zip(tmp_path)
    out = tmp_path / "out"

    n = bulk.import_bulk_zip(zpath, out, page_size=2)

    assert n == 3
    assert [p.name for p in sorted(out.glob("page_*.jsonl.gz"))] == [
        "page_00001.jsonl.gz",
        "page_00002.jsonl.gz",
    ]
    state = json.loads((out / "_state.json").read_text())
    assert state == {
        "next_token": None,
        "pages": 2,
        "studies": 3,
        "since": None,
        "source": "bulk_zip",
        "archive": "ctg.zip",
    }
    rows = read_pages(out)
    assert rows == [restricted(r) for r in recs]
    assert not any("resultsSection" in r for r in rows)
    assert flatten.flatten(out, tmp_path / "pq")["studies"] == 3


def test_refuses_existing_pages_unless_overwrite(tmp_path):
    zpath, _ = make_zip(tmp_path)
    out = tmp_path / "out"
    bulk.import_bulk_zip(zpath, out, page_size=2)

    with pytest.raises(ValueError):
        bulk.import_bulk_zip(zpath, out, page_size=2)

    n = bulk.import_bulk_zip(zpath, out, page_size=3, overwrite=True)
    assert n == 3
    assert [p.name for p in out.glob("page_*.jsonl.gz")] == ["page_00001.jsonl.gz"]
    assert json.loads((out / "_state.json").read_text())["pages"] == 1


def test_empty_zip_is_not_marked_finished(tmp_path):
    zpath = tmp_path / "empty.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("readme.txt", "no studies")
    out = tmp_path / "out"

    with pytest.raises(ValueError, match="no .json"):
        bulk.import_bulk_zip(zpath, out)

    assert not (out / "_state.json").exists()
    assert not list(out.glob("page_*.jsonl.gz"))


def test_bad_member_error_names_the_member(tmp_path):
    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("00/NCT00000000.json", "{not json")

    with pytest.raises(ValueError, match="NCT00000000.json"):
        bulk.import_bulk_zip(zpath, tmp_path / "out")
