from clinical_trials import config


def test_project_path_points_inside_repo():
    assert config.project_path("pyproject.toml").exists()


def test_pg_dsn_prefers_env(monkeypatch):
    monkeypatch.setenv("PG_DSN", "postgresql://u@h/db")
    assert config.pg_dsn() == "postgresql://u@h/db"
