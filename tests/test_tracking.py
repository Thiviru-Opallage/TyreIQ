import mlflow

from tyreiq.training import track


def test_mlflow_sqlite_records_metrics_and_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "evaluation.json").write_text("{}", encoding="utf-8")
    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    report = {
        "selected_model": "Gradient boosting",
        "data_sha256": "test-digest",
        "split": {"development": ["2021-01"], "calibration": ["2022-11"], "test": ["2022-20"]},
        "models": [{"model": "Gradient boosting", "cv_race_mae": 1.2}],
        "coverage": [{"bucket": "1–3", "coverage": 0.8}],
    }
    previous = mlflow.get_tracking_uri()
    try:
        run_id = track(uri, report, directory)
        client = mlflow.tracking.MlflowClient(tracking_uri=uri)
        run = client.get_run(run_id)
        assert run.data.params["test_races"] == "2022-20"
        assert run.data.metrics["gradient_boosting.cv_race_mae"] == 1.2
        assert run.data.metrics["interval_coverage_1_3"] == 0.8
        assert [artifact.path for artifact in client.list_artifacts(run_id)] == ["evaluation.json"]
    finally:
        mlflow.set_tracking_uri(previous)
