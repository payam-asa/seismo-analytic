"""Settings file: save → load gives back the same values, and the app widgets take the loaded values."""
import json
import os

import numpy as np
import pytest

from seismoanalytic.settings import SETTINGS_KEYS, apply_settings, settings_dict, settings_json


def test_round_trip_plain_dict():
    state = {"hb": 40.0, "hcomb": "rotdpp", "h_first": True, "inv_nrand": 5000, "gm_asi": (0.1, 0.5),
             "inv_seed": np.int64(7), "wf": 3, "unrelated": object()}
    lim = {"group": "0.65-3.0", "rows": {"Vs_min (m/s)": [100, 300, 300, 300]}}
    txt = settings_json(state, "0.1.0", lim)
    d = json.loads(txt)
    assert d["version"] == "0.1.0" and d["inversion_limits"] == lim
    assert "wf" not in d["settings"] and "unrelated" not in d["settings"]   # record-specific / not a setting
    new = {}
    n, lim2, ver = apply_settings(new, txt)
    assert n == 6 and lim2 == lim and ver == "0.1.0"
    assert new == {"hb": 40.0, "hcomb": "rotdpp", "h_first": True, "inv_nrand": 5000, "gm_asi": (0.1, 0.5),
                   "inv_seed": 7}


def test_unknown_keys_ignored_and_bad_file_rejected():
    new = {}
    n, _, _ = apply_settings(new, {"settings": {"hb": 30.0, "from_a_future_version": 1}})
    assert n == 1 and new == {"hb": 30.0}
    with pytest.raises(ValueError):
        apply_settings({}, {"something": "else"})


def test_nan_and_arrays_are_not_saved():
    d = settings_dict({"hb": float("nan"), "h_fmin": np.float64(0.2)}, "x")
    assert d["settings"] == {"h_fmin": 0.2}


def test_keys_exist_in_app():
    app = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "seismoanalytic", "webapp", "app.py"), encoding="utf-8").read()
    def present(k):
        if f'key="{k}"' in app:
            return True
        prefix, rest = k.split("_", 1) if "_" in k else (k, "")
        return f'anti_trigger_inputs("{prefix}"' in app and f'key=f"{{prefix}}_{rest}"' in app
    missing = [k for k in SETTINGS_KEYS if not present(k)]
    assert not missing, missing


def test_loaded_values_reach_the_widgets():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "seismoanalytic", "webapp", "app.py")
    at = testing.AppTest.from_file(app, default_timeout=300)
    at.run()
    saved = {"settings": {"source": "Synthetic demo", "demo_min": 10, "hb": 35.0, "hcomb": "arithmetic",
                          "h_fmin": 0.1, "inv_nrand": 5000}}
    apply_settings(at.session_state, saved)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.number_input(key="hb").value == 35.0
    assert at.selectbox(key="hcomb").value == "arithmetic"
    assert at.number_input(key="h_fmin").value == 0.1
    assert at.select_slider(key="inv_nrand").value == 5000
