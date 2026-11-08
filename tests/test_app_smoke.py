"""Runs the whole web app headless on the synthetic demo and checks that no tab raises.
Needs streamlit; run: python -m pytest -q tests/test_app_smoke.py"""
import os

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def _run(at):
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_runs_on_synthetic_demo():
    at = testing.AppTest.from_file(APP, default_timeout=300)
    _run(at)                                            # landing page, no data
    at.sidebar.radio[0].set_value("Synthetic demo")
    _run(at)
    at.sidebar.slider[0].set_value(10)                  # 10-min record keeps the test quick
    _run(at)
    at.number_input(key="sens").set_value(3.0e9)        # calibrated run: physical units
    _run(at)
    assert any("Counts ÷ 3e+09" in c.value for c in at.sidebar.caption)
