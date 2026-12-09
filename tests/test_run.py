"""Flag validation for the ingest CLI."""

from __future__ import annotations

import pytest

from clinical_trials.ingest import run


@pytest.mark.parametrize(
    "flag", ["--skip-flatten", "--openalex-only", "--skip-download", "--download-only"]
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
