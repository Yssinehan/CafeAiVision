from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_navigation_pages_render_without_exceptions():
    app = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard.py"), default_timeout=45
    ).run()
    assert not app.exception

    for page in (
        "Dashboard",
        "Détection photo",
        "Calibration",
        "Analyse vidéo",
        "Évaluation",
        "Model Benchmark",
        "DATASET STUDIO",
    ):
        app.sidebar.radio[0].set_value(page)
        app.run()
        assert app.sidebar.radio[0].value == page
        assert not app.exception, f"Navigation page failed: {page}"

    assert any("Dataset Studio" in item.value for item in app.title)
