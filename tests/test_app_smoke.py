"""Runs the whole web app headless on the synthetic demo and checks that no tab raises.
Needs streamlit; run: python -m pytest -q tests/test_app_smoke.py"""
import os

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "seismoanalytic", "webapp", "app.py")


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


def test_hvsr_tab_new_options_run():
    """Horizontal combinations (RotD50, single azimuth) and azimuthal HVSR on the synthetic demo."""
    at = testing.AppTest.from_file(APP, default_timeout=600)
    _run(at)
    at.sidebar.radio[0].set_value("Synthetic demo")
    _run(at)
    at.sidebar.slider[0].set_value(10)
    _run(at)
    for comb in ("rotdpp", "arithmetic", "azimuth"):
        at.selectbox(key="hcomb").set_value(comb)
        _run(at)
    at.number_input(key="h_az").set_value(90.0)
    _run(at)
    for comb in ("maximum", "rotdpp"):
        at.selectbox(key="hcomb").set_value(comb)
        _run(at)
    at.number_input(key="rot_step").set_value(15.0)
    at.number_input(key="rot_pp").set_value(100.0)
    at.selectbox(key="f0_dist").set_value("normal")
    at.selectbox(key="curve_dist").set_value("normal")
    _run(at)
    at.selectbox(key="hcomb").set_value("quadratic")
    _run(at)
    at.checkbox(key="h_first").set_value(True)
    _run(at)
    assert any("A&L" in str(c.value) or "Albarello" in str(c.value) for c in at.caption)
    at.selectbox(key="az_step").set_value(30)
    at.checkbox(key="az_run").set_value(True)
    _run(at)
    assert any("All azimuths" in c.value for c in at.caption)
    at.radio(key="az_view").set_value("3D surface")
    _run(at)
    # tab 5 (diffuse field) runs on every rerun
    assert any(m.label == "A0 (diffuse field)" for m in at.metric)
    at.number_input(key="df_win").set_value(60.0)
    _run(at)
    # inversion in tab 5 (MHVSR curve of the demo; smallest search to keep the test fast)
    at.select_slider(key="inv_nrand").set_value(5000)
    _run(at)
    at.button(key="inv_run").click()
    _run(at)
    assert any(m.label == "Vs30 median (m/s)" for m in at.metric)
    assert any("ambient-noise curve" in w.value for w in at.warning)
    assert any("NEHRP class probabilities" in str(m.value) for m in at.markdown)
    assert any("not validated" in w.value for w in at.warning)       # noise curve: Vs30 range not validated
    # custom limits (one parametrisation, Table 1 preset), with the wide 4-layer preset too
    at.radio(key="inv_method").set_value(at.radio(key="inv_method").options[1])
    _run(at)
    at.button(key="inv_run").click()
    _run(at)
    assert any("not been validated" in i.value for i in at.info)
    at.selectbox(key="inv_group").set_value("wide, 4 layers")
    _run(at)
    at.button(key="inv_run").click()
    _run(at)
    assert any(m.label == "Vs30 median (m/s)" for m in at.metric)
