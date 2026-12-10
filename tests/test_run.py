"""Flag validation for the ingest CLI."""

from __future__ import annotations

import pytest

from clinical_trials.ingest import run


@pytest.mark.parametrize(
    "flag", ["--skip-flatten", "--openalex-only", "--skip-download", "--download-only", "--skip-openalex"]
)
def test_full_only_flags_rejected_in_fixtures_mode(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        run._parse_args(["--mode", "fixtures", flag])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


def test_since_rejected_in_fixtures_mode():
    with pytest.raises(SystemExit):
        run._parse_args(["--mode", "fixtures", "--since", "2024-01-01"])


def test_openalex_only_conflicts_with_since():
    with pytest.raises(SystemExit):
        run._parse_args(["--mode", "full", "--openalex-only", "--since", "2024-01-01"])


def test_full_mode_accepts_new_flags():
    args = run._parse_args(["--mode", "full", "--skip-download", "--skip-flatten"])
    assert args.skip_flatten and not args.openalex_only
    assert run._parse_args(["--mode", "full", "--openalex-only"]).openalex_only


def test_downloaded_since_reads_state(tmp_path):
    assert run._downloaded_since(tmp_path) is None  # no download yet: replace semantics
    (tmp_path / "_state.json").write_text('{"pages": 1, "since": null}')
    assert run._downloaded_since(tmp_path) is None  # a full download
    (tmp_path / "_state.json").write_text('{"pages": 1, "since": "2026-12-01"}')
    assert run._downloaded_since(tmp_path) == "2026-12-01"  # an increment: merge
