"""Command line: info, hvsr (noise and earthquake, settings file from the app), outputs."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from obspy import Trace, UTCDateTime

from seismoanalytic.cli import build_parser, find_files, main
from seismoanalytic.settings import hvsr_options_from_settings
from seismoanalytic.synthetic import noise_with_resonance

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))


def _noise_station(folder, sta, f0, seed):
    r = noise_with_resonance(f0=f0, a0=4.0, fs=50.0, duration_s=900, seed=seed)
    os.makedirs(folder, exist_ok=True)
    for c in "ENZ":
        tr = Trace((r.data[c] * 1e6).astype(np.float32))
        tr.stats.update(dict(network="XX", station=sta, channel="HH" + c, sampling_rate=50.0,
                             starttime=UTCDateTime(2026, 1, 1)))
        tr.write(os.path.join(folder, f"{sta}.HH{c}.mseed"), format="MSEED")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    _noise_station(str(d / "STA1"), "STA1", 1.0, 1)
    _noise_station(str(d / "STA2"), "STA2", 3.0, 2)
    (d / "notes.csv").write_text("not,data\n")
    (d / "broken.mseed").write_bytes(b"this is not seismic data")
    return d


def test_find_files_skips_tables_and_info_lists_records(data, capsys):
    files = find_files([str(data)])
    assert not any(f.endswith(".csv") for f in files) and len(files) == 7
    assert main(["info", str(data)]) == 0
    out = capsys.readouterr().out
    assert "STA1" in out and "STA2" in out


def test_hvsr_noise_batch_outputs(data, tmp_path):
    out = tmp_path / "res"
    assert main(["hvsr", "--batch", str(data), "--out", str(out), "--quiet", "--anti-trigger", "rms"]) == 0
    s = pd.read_csv(out / "summary.csv").set_index("station")
    assert s.loc["STA1", "f0_Hz"] == pytest.approx(1.0, rel=0.06)
    assert s.loc["STA2", "f0_Hz"] == pytest.approx(3.0, rel=0.06)
    curve = pd.read_csv(out / "STA1_HH_hvsr.csv", comment="#")
    assert {"freq_Hz", "hv_lognormal_mean", "sigma_ln"} <= set(curve.columns)
    assert (out / "STA1_HH.hv").read_text(encoding="utf-8").startswith("# GEOPSY output version 1.1")
    used = json.loads((out / "settings_used.json").read_text(encoding="utf-8"))
    assert used["hvsr_config"]["anti_trigger"] == "rms"


def test_settings_file_from_app_is_applied_and_cli_wins(data, tmp_path):
    app_settings = {"app": "Seismo Analytic", "version": "0.1.0", "settings": {
        "hcomb": "quadratic", "hb": 40.0, "h_win": 60.0, "h_ovl": 0.0, "h_first": True,
        "h_at": "1-s RMS burst check", "h_trans": 4.0, "mode": "Ambient noise (MHVSR)", "sens": 1.0,
        "use_bp": True, "bp_lo": 0.1, "bp_hi": 20.0}}
    opt = hvsr_options_from_settings(app_settings)
    assert opt["config"]["h_combine"] == "quadratic" and opt["config"]["anti_trigger"] == "rms"
    assert opt["band"] == (0.1, 20.0) and opt["mode"] == "noise"
    sf = tmp_path / "s.json"
    sf.write_text(json.dumps(app_settings))
    out = tmp_path / "res"
    assert main(["hvsr", str(data / "STA1"), "--settings", str(sf), "--ko-b", "30", "--out", str(out),
                 "--quiet"]) == 0
    cfg = json.loads((out / "settings_used.json").read_text(encoding="utf-8"))["hvsr_config"]
    assert cfg["h_combine"] == "quadratic" and cfg["noise_win_s"] == 60.0 and cfg["ko_b"] == 30.0
    assert cfg["combine_before_smoothing"] is True


def test_group_record_and_parser():
    p = build_parser()
    a = p.parse_args(["hvsr", "x", "--group", "record", "--combine", "total", "--bandpass", "0.1", "20"])
    assert a.group == "record" and a.combine == "total" and a.bandpass == [0.1, 20.0]
    with pytest.raises(SystemExit):
        p.parse_args(["hvsr", "--combine", "nonsense"])


def test_hvsr_earthquake_kiknet_synthetic(tmp_path):
    import validate_kiknet as vk
    d = tmp_path / "kik"
    vk.make_synthetic(str(d), n_stations=1, events=3)
    out = tmp_path / "res"
    assert main(["hvsr", "--batch", str(d), "--mode", "earthquake", "--picks", "header", "--out", str(out),
                 "--quiet", "--noise-min", "5", "--p-pad", "1"]) == 0
    s = pd.read_csv(out / "summary.csv")
    surf = s[s["position"] == "surface"].iloc[0]
    assert surf["n_curves"] == 3 and surf["f0_Hz"] == pytest.approx(2.0, rel=0.12)
    assert set(s["position"]) == {"surface", "borehole"}


def test_app_passes_options_to_streamlit(monkeypatch):
    import seismoanalytic.cli as cli
    seen = {}
    def fake_call(cmd):
        seen["cmd"] = cmd
        return 0
    monkeypatch.setattr(cli.subprocess, "call", fake_call)
    assert main(["app", "--server.port", "8502", "--server.headless", "true"]) == 0
    assert seen["cmd"][-4:] == ["--server.port", "8502", "--server.headless", "true"]
    assert seen["cmd"][-5].endswith("app.py")
    with pytest.raises(SystemExit):
        main(["info", "--no-such-option"])
