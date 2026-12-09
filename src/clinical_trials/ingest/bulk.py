"""Import a full snapshot from the registry's official bulk archive (ctg-studies.json.zip).

The archive is untrusted input: it is only read as a zip stream and parsed with json.loads;
nothing is extracted to disk or executed. Output pages match what `ctgov.download_snapshot`
writes, so `run --mode full --skip-download` works on the directory.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import zipfile
from pathlib import Path

from clinical_trials import config
from clinical_trials.ingest.ctgov import FIELDS, STATE_FILE

# API field name -> protocolSection key ("IdentificationModule" -> "identificationModule").
PROTOCOL_KEYS = {f: f[0].lower() + f[1:] for f in FIELDS if f != "HasResults"}
# ConditionBrowseModule lives under derivedSection in the archive, not protocolSection.
DERIVED_KEYS = {"conditionBrowseModule"}
PROTOCOL_KEEP = set(PROTOCOL_KEYS.values()) - DERIVED_KEYS


def restrict(study: dict) -> dict:
    """Keep only the parts downstream code uses."""
    proto = study.get("protocolSection") or {}
    out: dict = {"protocolSection": {k: v for k, v in proto.items() if k in PROTOCOL_KEEP}}
    derived = {k: v for k, v in (study.get("derivedSection") or {}).items() if k in DERIVED_KEYS}
    if derived:
        out["derivedSection"] = derived
    out["hasResults"] = bool(study.get("hasResults", False))
    return out


def _write_page(out_dir: Path, number: int, studies: list[dict]) -> None:
    with gzip.open(out_dir / f"page_{number:05d}.jsonl.gz", "wt", encoding="utf-8") as fh:
        for s in studies:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")


def import_bulk_zip(
    zip_path: Path, out_dir: Path, *, page_size: int = 1000, overwrite: bool = False
) -> int:
    """Stream the archive into `page_NNNNN.jsonl.gz` files; return the number of studies."""
    zip_path, out_dir = Path(zip_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("page_*.jsonl.gz"))
    if existing:
        if not overwrite:
            raise ValueError(f"{out_dir} already has page files; pass overwrite=True to replace")
        for p in existing:
            p.unlink()
    (out_dir / STATE_FILE).unlink(missing_ok=True)

    pages = studies = 0
    batch: list[dict] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.endswith(".json"):
                continue
            try:
                with zf.open(info) as fh:
                    batch.append(restrict(json.loads(fh.read())))
            except (ValueError, TypeError, AttributeError, zipfile.BadZipFile) as exc:
                raise ValueError(f"cannot import archive member {info.filename!r}: {exc}") from exc
            if len(batch) >= page_size:
                pages += 1
                studies += len(batch)
                _write_page(out_dir, pages, batch)
                batch = []
                if pages % 50 == 0:
                    print(f"bulk import: {pages} pages, {studies} studies", file=sys.stderr)
    if batch:
        pages += 1
        studies += len(batch)
        _write_page(out_dir, pages, batch)

    if studies == 0:
        raise ValueError(f"{zip_path} contains no .json study members; nothing imported")

    state = {
        "next_token": None,
        "pages": pages,
        "studies": studies,
        "since": None,
        "source": "bulk_zip",
        "archive": zip_path.name,
    }
    tmp = out_dir / (STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, out_dir / STATE_FILE)  # atomic
    return studies


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("zip_path", type=Path)
    ap.add_argument("--out", type=Path, default=config.RAW_DIR / "ctgov" / config.SNAPSHOT_DATE)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    n = import_bulk_zip(args.zip_path, args.out, overwrite=args.overwrite)
    print(f"imported {n} studies into {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
