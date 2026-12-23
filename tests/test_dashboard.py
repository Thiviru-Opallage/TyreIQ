from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_dashboard_guides_first_run_without_model_artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv("TYREIQ_ARTIFACTS", str(tmp_path))
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception
    assert app.subheader[0].value == "Load historical races"
    assert any("tyreiq train" in element.proto.body for element in app.get("html"))
