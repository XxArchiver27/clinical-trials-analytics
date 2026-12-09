"""Tests for flattening raw JSONL into Parquet tables."""

from __future__ import annotations

import gzip
import json
import shutil
from datetime import date

import duckdb

from clinical_trials.config import FIXTURES_DIR
from clinical_trials.ingest import flatten

TABLES = ["studies", "conditions", "condition_mesh", "interventions", "locations", "references"]


def write_page(path, studies):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for s in studies:
            fh.write(json.dumps(s) + "\n")


def study(nct, status="COMPLETED", updated="2020-01-01", **protocol):
    proto = {
        "identificationModule": {"nctId": nct, "briefTitle": f"Title {nct}"},
        "statusModule": {
            "overallStatus": status,
            "lastUpdatePostDateStruct": {"date": updated},
        },
    }
    proto.update(protocol)
    return {"protocolSection": proto, "hasResults": False}


def query(out_dir, sql):
    return duckdb.sql(
        sql.format(**{t: f"'{out_dir / (t + '.parquet')}'" for t in TABLES})
    ).fetchall()


def test_flatten_fixture_counts(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    shutil.copy(FIXTURES_DIR / "ctgov_sample.jsonl.gz", src)
    with gzip.open(src / "ctgov_sample.jsonl.gz", "rt") as fh:
        ids = {json.loads(line)["protocolSection"]["identificationModule"]["nctId"] for line in fh}
    out = tmp_path / "out"

    counts = flatten.flatten(src, out)

    assert set(counts) == set(TABLES)
    assert counts["studies"] == len(ids)
    for table in TABLES:
        assert counts[table] > 0, table
        assert (out / f"{table}.parquet").exists()
    assert query(out, "select count(*) from {studies}")[0][0] == counts["studies"]
    kinds = {r[0] for r in query(out, "select distinct kind from {condition_mesh}")}
    assert kinds == {"mesh", "ancestor"}
    row = query(
        out,
        "select start_date, start_date_precision from {studies} where nct_id = 'NCT00779077'",
    )[0]
    assert row == (date(2009, 1, 1), "month")


def test_parse_partial_date_cases():
    assert flatten.parse_partial_date("2011-07") == (date(2011, 7, 1), "month")
    assert flatten.parse_partial_date("2011") == (date(2011, 1, 1), "year")
    assert flatten.parse_partial_date("2011-07-15") == (date(2011, 7, 15), "day")
    assert flatten.parse_partial_date(None) == (None, None)
    assert flatten.parse_partial_date("") == (None, None)


def test_duplicate_nct_keeps_latest_update(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    old = study("NCT1", "RECRUITING", "2019-05-01", conditionsModule={"conditions": ["A", "B"]})
    new = study("NCT1", "COMPLETED", "2021-03-02", conditionsModule={"conditions": ["C"]})
    write_page(src / "page_00001.jsonl.gz", [new, study("NCT2")])
    write_page(src / "page_00002.jsonl.gz", [old])
    (src / "_state.json").write_text("{}")
    out = tmp_path / "out"

    counts = flatten.flatten(src, out)

    assert counts["studies"] == 2
    rows = query(
        out, "select overall_status, last_update_post_date from {studies} where nct_id = 'NCT1'"
    )
    assert rows == [("COMPLETED", date(2021, 3, 2))]
    conds = query(out, "select condition from {conditions} where nct_id = 'NCT1'")
    assert conds == [("C",)]


def test_missing_modules_do_not_crash(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    write_page(src / "page_00001.jsonl.gz", [study("NCT1")])
    full = study(
        "NCT2",
        designModule={"studyType": "INTERVENTIONAL", "phases": ["PHASE2", "PHASE3"]},
        referencesModule={"references": [{"pmid": "123", "type": "RESULT"}]},
    )
    write_page(src / "page_00002.jsonl.gz", [full])
    out = tmp_path / "out"

    counts = flatten.flatten(src, out)

    assert counts["studies"] == 2
    assert counts["references"] == 1
    row = query(out, "select study_type, phases from {studies} where nct_id = 'NCT1'")[0]
    assert row == (None, None)
    row = query(out, "select study_type, phases from {studies} where nct_id = 'NCT2'")[0]
    assert row == ("INTERVENTIONAL", "PHASE2|PHASE3")
    assert query(out, "select count(*) from {references} where nct_id = 'NCT1'")[0][0] == 0
