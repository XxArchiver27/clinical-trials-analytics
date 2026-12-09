"""Flatten raw ClinicalTrials.gov JSONL (gzip) into Parquet tables with DuckDB.

Every study is read as an untyped JSON value (`read_ndjson_objects`) and fields are pulled
out with JSON paths, so a module missing in some or all files yields NULLs / zero child rows
instead of a schema mismatch.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

PROTO = "$.protocolSection"
DATE_FIELDS = {
    "start": f"{PROTO}.statusModule.startDateStruct.date",
    "primary_completion": f"{PROTO}.statusModule.primaryCompletionDateStruct.date",
    "completion": f"{PROTO}.statusModule.completionDateStruct.date",
    "results_first_post": f"{PROTO}.statusModule.resultsFirstPostDateStruct.date",
    "study_first_submit": f"{PROTO}.statusModule.studyFirstSubmitDate",
    "study_first_post": f"{PROTO}.statusModule.studyFirstPostDateStruct.date",
    "last_update_post": f"{PROTO}.statusModule.lastUpdatePostDateStruct.date",
}


def parse_partial_date(s: str | None) -> tuple[date | None, str | None]:
    """Parse 'YYYY', 'YYYY-MM' or 'YYYY-MM-DD' into (first day of period, precision)."""
    if not s:
        return None, None
    parts = [int(p) for p in s.split("-")]
    precision = {1: "year", 2: "month", 3: "day"}[len(parts)]
    return date(parts[0], parts[1] if len(parts) > 1 else 1, parts[2] if len(parts) > 2 else 1), (
        precision
    )


def _studies_sql() -> str:
    def text(path: str) -> str:
        return f"json_extract_string(j, '{path}')"

    date_cols = ",\n".join(
        f"pdate({text(path)}) AS {name}_date, dprec({text(path)}) AS {name}_date_precision"
        for name, path in DATE_FIELDS.items()
    )
    return f"""
SELECT
    {text(PROTO + ".identificationModule.nctId")} AS nct_id,
    {text(PROTO + ".identificationModule.briefTitle")} AS brief_title,
    {text(PROTO + ".statusModule.overallStatus")} AS overall_status,
    {text(PROTO + ".statusModule.whyStopped")} AS why_stopped,
    {text(PROTO + ".designModule.studyType")} AS study_type,
    nullif(array_to_string(
        from_json(j -> '{PROTO}.designModule.phases', '["VARCHAR"]'), '|'), '') AS phases,
    {text(PROTO + ".designModule.designInfo.allocation")} AS allocation,
    {text(PROTO + ".designModule.designInfo.maskingInfo.masking")} AS masking,
    {text(PROTO + ".designModule.designInfo.primaryPurpose")} AS primary_purpose,
    {text(PROTO + ".sponsorCollaboratorsModule.leadSponsor.name")} AS lead_sponsor_name,
    {text(PROTO + ".sponsorCollaboratorsModule.leadSponsor.class")} AS lead_sponsor_class,
    coalesce(json_array_length(
        j -> '{PROTO}.sponsorCollaboratorsModule.collaborators'), 0) AS n_collaborators,
    CAST(json_extract(j, '{PROTO}.designModule.enrollmentInfo.count') AS BIGINT)
        AS enrollment_count,
    {text(PROTO + ".designModule.enrollmentInfo.type")} AS enrollment_type,
    coalesce(CAST(json_extract(j, '$.hasResults') AS BOOLEAN), false) AS has_results,
    {date_cols}
"""


def _child_sql(path: str, schema: str, select: str, extra: str = "") -> str:
    return f"""
SELECT nct_id, {select}
FROM (
    SELECT nct_id, unnest(from_json(j -> '{path}', '{schema}')) AS item {extra}
    FROM kept
)
"""


def _mesh_sql() -> str:
    parts = []
    for kind, key in (("mesh", "meshes"), ("ancestor", "ancestors")):
        parts.append(
            _child_sql(
                f"$.derivedSection.conditionBrowseModule.{key}",
                '[{"id":"VARCHAR","term":"VARCHAR"}]',
                f"item.id AS mesh_id, item.term AS term, '{kind}' AS kind",
            )
        )
    return " UNION ALL ".join(parts)


def flatten(src_dir: Path, out_dir: Path) -> dict[str, int]:
    """Flatten every `*.jsonl.gz` in `src_dir` into Parquet files in `out_dir`.

    Duplicate `nct_id`s keep only the version with the latest last-update date; child tables
    are built from that version alone. Returns {table: row_count}.
    """
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    files = sorted(str(p) for p in src_dir.glob("*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"no *.jsonl.gz files in {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(
        """
        CREATE MACRO pdate(s) AS CASE length(s)
            WHEN 10 THEN CAST(s AS DATE)
            WHEN 7 THEN CAST(s || '-01' AS DATE)
            WHEN 4 THEN CAST(s || '-01-01' AS DATE) END;
        CREATE MACRO dprec(s) AS CASE length(s)
            WHEN 10 THEN 'day' WHEN 7 THEN 'month' WHEN 4 THEN 'year' END;
        """
    )
    # Single thread + insertion order: `rid` then reflects file/line order, making ties
    # between versions with equal update dates deterministic.
    con.execute("SET threads = 1")
    con.execute("SET preserve_insertion_order = true")
    con.execute(
        """
        CREATE TEMP TABLE raw AS
        SELECT json AS j, filename, row_number() OVER () AS rid
        FROM read_ndjson_objects(?, filename = true)
        """,
        [files],
    )
    con.execute("RESET threads")
    con.execute(
        f"""
        CREATE TEMP TABLE kept AS
        SELECT j, json_extract_string(j, '{PROTO}.identificationModule.nctId') AS nct_id
        FROM raw
        WHERE nct_id IS NOT NULL
        QUALIFY row_number() OVER (
            PARTITION BY nct_id
            ORDER BY pdate(json_extract_string(
                j, '{DATE_FIELDS["last_update_post"]}')) DESC NULLS LAST, filename DESC, rid DESC
        ) = 1
        """
    )

    tables = {
        "studies": f"SELECT * FROM ({_studies_sql()} FROM kept)",
        "conditions": _child_sql(
            f"{PROTO}.conditionsModule.conditions", '["VARCHAR"]', "item AS condition"
        ),
        "condition_mesh": _mesh_sql(),
        "interventions": _child_sql(
            f"{PROTO}.armsInterventionsModule.interventions",
            '[{"type":"VARCHAR"}]',
            "item.type AS intervention_type",
        ),
        "locations": _child_sql(
            f"{PROTO}.contactsLocationsModule.locations",
            '[{"country":"VARCHAR"}]',
            "item.country AS country",
        ),
        "references": _child_sql(
            f"{PROTO}.referencesModule.references",
            '[{"pmid":"VARCHAR","type":"VARCHAR"}]',
            "item.pmid AS pmid, item.type AS reference_type",
        ),
    }
    counts: dict[str, int] = {}
    for name, sql in tables.items():
        target = str(out_dir / f"{name}.parquet").replace("'", "''")
        con.execute(f"COPY ({sql}) TO '{target}' (FORMAT PARQUET)")
        counts[name] = con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]
    con.close()
    return counts
