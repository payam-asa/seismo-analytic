"""KiK-net / K-NET reading, PS-log profiles, the Geopsy .hv reader, smoothing of the forward model and the joint
surface + borehole inversion that fixes the velocity-scaling ambiguity of H/V."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

from seismoanalytic.hvsr import compare_curves, read_geopsy_hv
from seismoanalytic.inversion import InvConfig, forward_hv, model_hv, run_inversion
from seismoanalytic.io import read_any, read_obspy_files
from seismoanalytic.kiknet import read_ps_log, vs30_from_profile, write_nied_ascii

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))


def _write_station(folder, kind="kik"):
    rng = np.random.default_rng(0)
    paths = []
    exts = ["NS1", "EW1", "UD1", "NS2", "EW2", "UD2"] if kind == "kik" else ["NS", "EW", "UD"]
    for k, ext in enumerate(exts):
        p = os.path.join(folder, f"IBRH130307111446.{ext}")
        amp = 0.01 * (2 if ext.endswith("2") else 1)
        direction = k + 1 if kind == "kik" else {"NS": "N-S", "EW": "E-W", "UD": "U-D"}[ext]
        write_nied_ascii(p, rng.standard_normal(4000) * amp, 100.0, direction, "IBRH13", 36.79, 140.57,
                         "2013/03/07 11:14:46", "2013/03/07 11:14:20", 36.5, 141.0, 40, 5.1)
        paths.append(p)
    return paths


def test_kiknet_surface_and_borehole_are_separate_records_in_m_s2(tmp_path):
    paths = _write_station(str(tmp_path))
    recs = sorted(read_obspy_files(paths), key=lambda r: r.position)
    assert [r.position for r in recs] == ["borehole", "surface"]
    for r, amp in zip(recs, (0.01, 0.02)):
        assert r.units == "m/s²" and r.prefix == "HN" and set(r.data) == set("ENZ")
        assert np.std(r.data["E"]) == pytest.approx(amp, rel=0.05)
        assert r.meta["mag"] == 5.1 and r.meta["origin"].startswith("2013-03-07T02:14:20")   # JST -> UTC
    assert len(read_any([(os.path.basename(p), open(p, "rb").read()) for p in paths])) == 2


def test_knet_files_group_into_one_record(tmp_path):
    paths = _write_station(str(tmp_path), "knet")
    recs = read_obspy_files(paths)
    assert len(recs) == 1 and recs[0].position == "" and recs[0].units == "m/s²"


def test_ps_log_formats_and_vs30():
    a = read_ps_log("top_m,bottom_m,vs_m_s,vp_m_s\n0,10,150,1500\n10,30,300,1700\n30,,600,2000\n")
    assert vs30_from_profile(a)[0] == pytest.approx(30 / (10 / 150 + 20 / 300))
    b = read_ps_log("# depth of layer bottoms\nDepth(m)\tVs(m/s)\n10\t150\n30\t300\n50\t600\n")
    assert list(b["top_m"]) == [0, 10, 30] and vs30_from_profile(b)[0] == pytest.approx(30 / (10 / 150 + 20 / 300))
    c = read_ps_log("depth_m vs_km_s\n0 0.15\n10 0.3\n")                      # tops, km/s
    v, extrap, covered = vs30_from_profile(c)
    assert c["vs_m_s"].iloc[0] == 150 and not extrap and v == pytest.approx(30 / (10 / 150 + 20 / 300))
    d = read_ps_log("top_m,bottom_m,vs_m_s\n0,10,150\n10,20,300\n")              # ends at 20 m: extrapolated
    assert vs30_from_profile(d)[1] is True
    with pytest.raises(ValueError):
        read_ps_log("a,b\n1,2\n")


def test_geopsy_hv_reader_and_compare():
    txt = ("# GEOPSY output version 1.1\n# Number of windows = 32\n# f0 from average\t0.7466\n"
           "# f0 from windows\t0.74\t0.70\t0.78\n# Frequency\tAverage\tMin\tMax\n"
           "0.2\t1.1\t0.9\t1.3\n0.75\t4.1\t3.2\t5.0\n10\t0.8\t0.6\t1.0\n")
    r = read_geopsy_hv(txt, "a.hv")
    assert r["meta"]["n_windows"] == 32 and r["meta"]["f0_average"] == 0.7466
    assert r["meta"]["f0_windows"] == (0.74, 0.70, 0.78) and list(r["hv"]) == [1.1, 4.1, 0.8]
    f = np.geomspace(0.2, 10, 40)
    hv = 1.03 * np.exp(np.interp(np.log(f), np.log(r["freq"]), np.log(r["hv"])))
    c = compare_curves(f, hv, r)
    assert c["median_abs_diff_pct"] == pytest.approx(3.0, abs=1e-6) and c["f0_diff_pct"] == 0.0
    assert list(read_geopsy_hv("freq_Hz,hv\n1,2\n2,3\n")["hv"]) == [2, 3]


def _model(scale=1.0):
    return dict(h=np.array([[6.0, 14, 40]]) * scale, vs=np.array([[140.0, 260, 520, 1400]]) * scale,
                vp=np.array([[470.0, 760, 1300, 2600]]) * scale, rho=np.array([[1700.0, 1850, 2000, 2300]]))


def test_smoothed_forward_model():
    f = np.geomspace(0.3, 20, 120)
    raw = forward_hv(_model(), f, InvConfig())[0]
    assert np.allclose(model_hv(_model(), f, InvConfig(ko_b=0)), raw)
    sm = model_hv(_model(), f, InvConfig(ko_b=20))[0]
    assert sm.max() < raw.max() and abs(np.argmax(sm) - np.argmax(raw)) <= 2


def test_surface_hv_is_scale_invariant_but_borehole_is_not():
    f = np.geomspace(0.3, 20, 120)
    s1 = forward_hv(_model(1.0), f, InvConfig())[0]
    s3 = forward_hv(_model(3.0), f, InvConfig())[0]
    assert np.allclose(s1, s3, rtol=1e-6)                                  # same surface H/V
    b1 = forward_hv(_model(1.0), f, InvConfig(sensor_z=100.0))[0]
    b3 = forward_hv(_model(3.0), f, InvConfig(sensor_z=100.0))[0]
    assert np.max(np.abs(np.log(b1 / b3))) > 0.3                          # borehole H/V differs


def test_joint_inversion_runs_and_constrains_vs30():
    f = np.geomspace(0.3, 20, 80)
    from seismoanalytic.kiknet import WIDE_BOUNDS
    cfg = InvConfig(bounds=WIDE_BOUNDS, n_random=4000, n_iter=8)
    hv_s = forward_hv(_model(), f, cfg)[0]
    hv_b = forward_hv(_model(), f, InvConfig(sensor_z=100.0))[0]
    sig = np.full(len(f), 0.1)
    f0 = f[np.argmax(hv_s)]
    surf = run_inversion(f, hv_s, sig, f0, cfg)
    joint = run_inversion(f, hv_s, sig, f0, cfg, extra=[(f, hv_b, sig, f[np.argmax(hv_b)],
                                                        InvConfig(bounds=WIDE_BOUNDS, sensor_z=100.0))])
    true = 30 / (6 / 140 + 14 / 260 + 10 / 520)
    assert abs(np.log(joint["vs30_median"] / true)) < 0.15
    # surface alone: often a narrow range in the wrong place (the scale is set by the search limits)
    assert abs(np.log(joint["vs30_median"] / true)) < abs(np.log(surf["vs30_median"] / true))


def test_script_end_to_end_on_synthetic_stations(tmp_path):
    import validate_kiknet as vk
    data = tmp_path / "data"
    vk.make_synthetic(str(data), n_stations=2, events=3)
    df = vk.run(str(data), str(tmp_path / "out"), sensor="joint", n_random=4000, make_figures=False,
                verbose=False, stations_csv=str(data / "stations.csv"))
    ok = df.dropna(subset=["vs30_median"])
    assert len(ok) == 2
    assert (np.abs(np.log(ok["ratio"].astype(float))) < 0.2).all()
    assert (np.abs(ok["f0_diff_pct"].astype(float)) < 15).all()


def test_script_refuses_data_inside_repo():
    import validate_kiknet as vk
    with pytest.raises(SystemExit):
        vk.run(os.path.join(vk.REPO, "validation"), "/tmp/x", make_figures=False, verbose=False)


def _fake_site_database(path):
    """A tiny SiteData sheet in the layout of Zhu et al. (2020): group, subgroup, column-name and unit rows."""
    names = ["No.", "Site Code", "Network", "Prefecture", "Seismograph", "Site Name", "Latitude", "Longitude",
             "Zborehole", "VS30", "VS Inversion", "Number of Recordings Ne", "f0, HV", "A0, HV",
             "No.of Sign. Peaks ", "VS30"]
    rows = [  # code, net, Zb, Vs30, inversion, Ne, f0, A0, peaks, J-SHIS Vs30
        ("AAAH01", "KiK-net", 100, 900, 0, 500, 9.0, 5.0, 1, 1),
        ("AAAH02", "KiK-net", 100, 400, 0, 900, 5.0, 8.0, 1, 1),
        ("AAAH03", "KiK-net", 100, 410, 0, 300, 5.0, 8.0, 1, 1),
        ("AAAH04", "KiK-net", 100, 250, 1, 900, 2.0, 9.0, 1, 1),   # Vs inversion: out
        ("AAAH05", "KiK-net", 50, 250, 0, 900, 2.0, 9.0, 1, 1),    # shallow borehole: out
        ("AAAH06", "KiK-net", 200, 160, 0, 400, 1.5, 7.0, 1, 1),
        ("AAAH07", "KiK-net", 200, 170, 0, 400, 1.5, 7.0, 2, 1),   # two peaks: out
        ("AAA001", "K-NET", 20, 300, 0, 900, 3.0, 6.0, 1, 1),      # K-NET: out
    ]
    body = [[i + 1, c, n, "X", "s", "N", 35.0, 139.0, zb, v, inv, ne, f0, a0, pk, js]
            for i, (c, n, zb, v, inv, ne, f0, a0, pk, js) in enumerate(rows)]
    head = [["Basic Information"] + [None] * 15, [None] * 16, names, [None] * 16]
    with pd.ExcelWriter(path) as w:
        pd.DataFrame(head + body).to_excel(w, sheet_name="SiteData", header=False, index=False)


def test_zhu_site_database_and_station_selection(tmp_path):
    from seismoanalytic.kiknet import read_zhu_site_database, select_kiknet_stations
    p = tmp_path / "db.xlsx"
    _fake_site_database(p)
    db = read_zhu_site_database(str(p))
    assert len(db) == 8 and db.loc[0, "vs30_log"] == 900        # first VS30 (PS logging), not J-SHIS
    sel = select_kiknet_stations(db, per_class=1)
    assert list(sel["station"]) == ["AAAH01", "AAAH02", "AAAH06"]  # B, C (most recordings), E
    assert list(sel["nehrp_log"]) == ["B", "C", "E"]


def test_zhu_hvsr_curve_is_compared(tmp_path):
    import validate_kiknet as vk
    from seismoanalytic.kiknet import read_zhu_hvsr
    f = np.geomspace(0.1, 30, 200)
    hv = 1 + 6 * np.exp(-np.log(f / 2.5) ** 2 / 0.05)
    (tmp_path / "HVSR_D_KiK_ABCH01.txt").write_text("\n".join(f"{a:.5f}\t{b:.5f}" for a, b in zip(f, hv)))
    ref = vk.find_zhu_curve(str(tmp_path), "ABCH01")
    assert vk.find_zhu_curve(str(tmp_path), "XYZH09") is None
    c = compare_curves(f, hv * 1.1, ref, 0.2, 20)
    assert abs(c["f0_ref"] - 2.5) < 0.1 and abs(c["median_abs_diff_pct"] - 10) < 0.5
    assert read_zhu_hvsr("0.1 1.0\n0.2 2.0\n")["hv"].tolist() == [1.0, 2.0]


def test_nied_soil_condition_file():
    """Layout of NIED's 'Soil condition data' download (values made up, not NIED data)."""
    text = (" No Thickness   Depth    Vp       Vs\n"
            "        (m)       (m)    (m/s)    (m/s)\n"
            " 1,    4.00,    4.00,  400.00,  150.00\n"
            " 2,   11.00,   15.00, 1200.00,  300.00\n"
            " 3,   15.00,   30.00, 1800.00,  600.00\n"
            " 4, -------, -------, 4000.00, 1800.00\n")
    p = read_ps_log(text, "XXXH01_soil.txt")
    assert p["top_m"].tolist() == [0, 4, 15, 30]
    assert np.isnan(p["bottom_m"].iloc[-1]) and p["vp_m_s"].iloc[-1] == 4000
    vs30, extrap, covered = vs30_from_profile(p)
    assert abs(vs30 - 30 / (4 / 150 + 11 / 300 + 15 / 600)) < 1e-6 and not extrap


def test_profile_finder_skips_zhu_curves(tmp_path):
    import validate_kiknet as vk
    (tmp_path / "zhu").mkdir()
    (tmp_path / "zhu" / "HVSR_D_KiK_ABCH01.txt").write_text("0.1 1.0\n")
    (tmp_path / "ABCH01").mkdir()
    (tmp_path / "ABCH01" / "ABCH01_soil_data.txt").write_text("x")
    assert vk.find_ps_file(str(tmp_path), "ABCH01", None).endswith("ABCH01_soil_data.txt")


def test_per_event_rejection_report(tmp_path):
    """Every record gets a status; strict settings reject events for the expected reason; FDWRA flags outliers."""
    from dataclasses import replace
    import validate_kiknet as vk
    data = tmp_path / "data"
    vk.make_synthetic(str(data), n_stations=1, events=3)
    files = vk.station_dirs(str(data))["SYNT01"]
    _, curves, _, _, ev = vk.station_curve(files, "surface", "S_coda", vk.EHV_CFG)
    assert len(ev) == 3 and [e["status"] for e in ev] == ["used"] * 3 and len(curves) == 3
    # NIED-like headers (origin rounded to the minute): P picked on the record, S = P + iasp91 S-P
    assert all(e["pick"].startswith("auto P") and e["iasp91_note"] == "header origin rounded to the minute"
               and abs(e["tp_s"] - 15.0) < 1.0 and e["epi_km"] > 0 and e["n_valid_freqs"] > 10 for e in ev)
    _, c2, _, _, ev2 = vk.station_curve(files, "surface", "S_coda", replace(vk.EHV_CFG, noise_min_s=500.0))
    assert not c2 and {e["status"] for e in ev2} == {"short_noise"}
    _, c3, _, _, ev3 = vk.station_curve(files, "surface", "S_coda", replace(vk.EHV_CFG, snr_min=1e12))
    assert not c3 and {e["status"] for e in ev3} == {"low_snr"}
    _, c4, _, _, ev4 = vk.station_curve(files, "surface", "S_coda", replace(vk.EHV_CFG, s_min_s=1e4))
    assert not c4 and {e["status"] for e in ev4} == {"short_window"}
    # FDWRA: the second used event is flagged, the others keep 'used' and get their own f0
    evs = [dict(status="used"), dict(status="low_snr"), dict(status="used"), dict(status="used")]
    vk.mark_fdwra(evs, dict(keep=np.array([True, False, True]), curve_f0=np.array([2.0, 7.0, 2.1]),
                            curve_A0=np.array([5.0, 3.0, 5.5])))
    assert [e["status"] for e in evs] == ["used", "low_snr", "fdwra", "used"] and evs[3]["event_f0_Hz"] == 2.1
    t = vk.rejection_summary(pd.DataFrame([dict(station="A", position="surface", status=e["status"]) for e in evs]))
    assert t.loc[("A", "surface")].to_dict() == dict(records=4, used=2, low_snr=1, fdwra=1)


def test_run_writes_event_table(tmp_path):
    import validate_kiknet as vk
    data = tmp_path / "data"
    vk.make_synthetic(str(data), n_stations=1, events=3)
    out = tmp_path / "out"
    df = vk.run(str(data), str(out), sensor="joint", n_random=2000, make_figures=False, verbose=False,
                stations_csv=str(data / "stations.csv"))
    ev = pd.read_csv(out / "kiknet_events.csv")
    assert len(ev) == 6 and set(ev["position"]) == {"surface", "borehole"}
    assert (ev["status"] == "used").sum() == df.loc[0, "n_kept"] + df.loc[0, "n_kept_borehole"]


def test_sbsr_forward_half_space():
    """Uniform half-space, borehole at z: |U(0)/U(z)| = 1/|cos(2 pi f z / Vs)| (no damping)."""
    from seismoanalytic.inversion import InvConfig, forward_sbsr
    m = dict(h=np.array([[5.0, 5.0, 5.0]]), vs=np.full((1, 4), 400.0), rho=np.full((1, 4), 2000.0))
    f = np.array([0.5, 1.0, 1.5, 3.0])
    cfg = InvConfig(sensor_z=50.0, kind="sbsr", damp_soil=0.0, damp_hs=0.0)
    r = forward_sbsr(m, f, cfg, smooth=False)[0]
    assert np.allclose(r, 1 / np.abs(np.cos(2 * np.pi * f * 50 / 400)), rtol=1e-6)
    with pytest.raises(ValueError):
        forward_sbsr(m, f, InvConfig(kind="sbsr"))


def test_sbsr_observed_matches_theory_and_late_start(tmp_path):
    """Synthetic records: the observed surface/borehole ratio follows the true profile's ratio; a header event
    whose P falls before the record start is labelled, not silently re-picked."""
    from obspy import UTCDateTime
    import validate_kiknet as vk
    data = tmp_path / "data"
    vk.make_synthetic(str(data), n_stations=1, events=3)
    files = vk.station_dirs(str(data))["SYNT01"]
    curves, _, ev = vk.station_sbsr(files, "S_coda", vk.EHV_CFG)
    assert len(curves) == 3 and all(e["status"] == "used" and e["position"] == "sbsr" for e in ev)
    from seismoanalytic.hvsr import curve_stats
    hv, _, _, _, _ = curve_stats(np.array(curves), vk.EHV_CFG, 1)
    log = pd.read_csv(data / "SYNT01" / "SYNT01_ps.csv")
    th = vk.log_sbsr(log, vk.EHV_CFG.grid, vk.EHV_CFG.ko_b, 100.0)
    band = (vk.EHV_CFG.grid > 1) & (vk.EHV_CFG.grid < 15) & np.isfinite(hv)
    assert np.median(np.abs(np.log(hv[band] / th[band]))) < 0.15
    rec = vk.read_obspy_files(files)[0]
    rec.meta["origin"] = str(UTCDateTime(rec.meta["origin"]) - 300.5)       # origin with seconds: trusted
    assert vk.arrival_times(rec)[3] == "P predicted before the record starts"
    assert vk.origin_is_rounded("2020-01-01T03:04:00") and not vk.origin_is_rounded("2020-01-01T03:04:07.2")


def test_run_with_sbsr(tmp_path):
    import validate_kiknet as vk
    data = tmp_path / "data"
    vk.make_synthetic(str(data), n_stations=1, events=3)
    df = vk.run(str(data), str(tmp_path / "out"), sensor="joint", n_random=2000, make_figures=True, verbose=False,
                stations_csv=str(data / "stations.csv"), sbsr=True, increasing=True)
    assert bool(df.loc[0, "sbsr"]) and df.loc[0, "n_events_sbsr"] == 3
    assert abs(np.log(df.loc[0, "ratio"])) < 0.25
    assert (tmp_path / "out" / "kiknet_sbsr.png").exists()


def test_layer_count_from_bounds_and_model_error():
    from seismoanalytic.inversion import InvConfig, _observation, unpack
    from seismoanalytic.kiknet import wide_bounds
    for n in (3, 4, 5):
        c = InvConfig(bounds=wide_bounds(n))
        m = unpack(np.full((2, c.n_par), 0.5), c)
        assert c.n_lay == n and m["h"].shape == (2, n) and m["vs"].shape == (2, n + 1) and len(c.damp) == n + 1
    assert wide_bounds(3)["vs"][0][0] == 80 and sum(r[1] for r in wide_bounds(3)["h"]) >= 300
    f = np.array([1.0, 2.0])
    w0 = _observation(f, [2.0, 3.0], [0.1, 0.3], 1.5, InvConfig())[2]
    w1 = _observation(f, [2.0, 3.0], [0.1, 0.3], 1.5, InvConfig(sigma_model=0.4))[2]
    assert np.allclose(w1, 1 / np.sqrt(np.array([0.1, 0.3]) ** 2 + 0.4 ** 2)) and (w1 < w0).all()


def test_run_pooled_covers_truth():
    """3/4/5-layer pooling with a model-error term (surface + borehole H/V, as at KiK-net): the true Vs30 of a
    synthetic 3-layer site falls inside the pooled P5-P95, and every parametrisation is summarised."""
    from seismoanalytic.inversion import InvConfig, forward_hv, run_pooled, vs30_of
    from seismoanalytic.kiknet import wide_bounds
    m = dict(h=np.array([[8.0, 20.0, 60.0]]), vs=np.array([[150.0, 300.0, 700.0, 2000.0]]),
             rho=np.array([[1800.0, 1900.0, 2100.0, 2400.0]]), nu=np.full((1, 4), 0.35))
    m["vp"] = m["vs"] * np.sqrt((2 - 2 * 0.35) / (1 - 2 * 0.35))
    f = np.geomspace(0.3, 20, 120)
    hv = forward_hv(m, f, InvConfig())[0]
    truth = float(vs30_of(m["h"], m["vs"])[0])
    cfgs = [InvConfig(bounds=wide_bounds(n), n_random=3000, n_iter=6, sigma_model=0.2) for n in (3, 4, 5)]
    hv_b = forward_hv(m, f, InvConfig(sensor_z=100.0))[0]     # borehole H/V fixes the velocity scale
    extra = [(f, hv_b, np.full_like(f, 0.1), float(f[np.argmax(hv)]), InvConfig(sensor_z=100.0))]
    out = run_pooled(f, hv, np.full_like(f, 0.1), float(f[np.argmax(hv)]), cfgs, extra=extra, parallel=False)
    assert [r["n_lay"] for r in out["runs"]] == [3, 4, 5] and any(r["kept"] for r in out["runs"])
    assert out["vs30_p05"] <= truth <= out["vs30_p95"]
    assert abs(sum(out["nehrp_share"].values()) - 1) < 1e-9 and len(out["model_sets"]) >= 1


def test_widen_vs30_lognormal():
    from seismoanalytic.inversion import vs30_summary, widen_vs30
    v = np.full(500, 300.0)
    w = widen_vs30(v, 0.3, n=40000)
    assert abs(np.std(np.log(w)) - 0.3) < 0.01 and abs(np.median(w) / 300 - 1) < 0.01
    assert widen_vs30(v, 0.0) is not None and np.all(widen_vs30(v, 0.0) == v)
    s = vs30_summary(w)
    assert s["vs30_p05"] < 300 < s["vs30_p95"] and abs(sum(s["nehrp_share"].values()) - 1) < 1e-9


def test_select_stations_cli_excludes_earlier_selection(tmp_path, monkeypatch):
    """--exclude leaves out the stations used to tune the method (independent test set)."""
    import subprocess
    import sys as _sys
    p = tmp_path / "db.xlsx"
    _fake_site_database(p)
    (tmp_path / "old.csv").write_text("station,ps_file,borehole_depth_m\nAAAH02,,100\n")
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts",
                          "select_kiknet_stations.py")
    r = subprocess.run([_sys.executable, script, "--db", str(p), "--out", str(tmp_path / "new"), "--per-class", "1",
                        "--exclude", str(tmp_path / "old.csv")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    st = pd.read_csv(tmp_path / "new" / "stations.csv")
    assert "AAAH02" not in set(st["station"]) and len(st) >= 1


def test_count_true_with_missing_station_rows():
    """Summary counts stay counts when some stations have no result (object column of numpy booleans)."""
    import validate_kiknet as vk
    df = pd.DataFrame([dict(station="A", ok=np.float64(1) < 2), dict(station="B", ok=np.float64(1) < 2),
                       dict(station="C", note="borehole depth missing"), dict(station="D", ok=np.float64(3) < 2)])
    ok = df.dropna(subset=["ok"])
    assert ok["ok"].dtype == object
    assert vk.count_true(ok["ok"]) == 2
    assert vk.count_true(pd.Series([True, False, True])) == 2
