"""Automated smoke tests that execute every Streamlit dashboard page."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGES = [
    "overview",
    "physics_analysis",
    "flow_visualization",
    "ml_prediction",
    "comparison",
    "dataset_explorer",
    "model_evaluation",
    "theory_documentation",
]

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


@pytest.mark.parametrize("page", PAGES)
def test_dashboard_page_executes_without_error(page):
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    at.switch_page(f"pages/{page}.py").run()
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.message for e in at.error]
    assert len(at.title) >= 1


def test_default_landing_page():
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    assert "Solid Rocket Motor Nozzle" in at.title[0].value
