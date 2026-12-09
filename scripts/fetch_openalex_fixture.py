"""Build data/fixtures/openalex_sample.json from the PMIDs of the committed CT.gov fixture.

Takes RESULT-type references with a PMID, asks OpenAlex for them and stores the
requested PMIDs together with the works found. Needs access to api.openalex.org.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd

from clinical_trials.ingest import flatten, openalex

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "fixtures"
OUT = SRC / "openalex_sample.json"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        flatten.flatten(SRC, Path(tmp))
        refs = pd.read_parquet(Path(tmp) / "references.parquet")
    refs = refs[(refs["reference_type"] == "RESULT") & refs["pmid"].notna()]
    pmids = sorted(set(refs["pmid"].astype(str)))
    works = openalex.fetch_works(pmids)
    payload = {
        "requested_pmids": pmids,
        "works": works.sort_values("pmid").to_dict(orient="records"),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=int) + "\n")
    print(f"requested {len(pmids)} PMIDs, found {len(works)} -> {OUT}")


if __name__ == "__main__":
    main()
