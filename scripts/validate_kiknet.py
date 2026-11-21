"""Borehole validation of the EHVSR inversion: Vs30 from earthquake H/V at KiK-net stations against the Vs30 of
the same stations' PS-logging profiles.

For every station: surface (or borehole) records -> P and S from the file header (event location, iasp91; falls
back to automatic picks) -> EHVSR of each event -> lognormal mean curve of >= 3 events -> inversion with the
Kawase et al. (2011) forward model (seismoanalytic.inversion) -> Vs30 median and P5/P16/P84/P95 -> compared with
the Vs30 of the measured profile.

Data layout (keep it OUTSIDE this repository: NIED's terms forbid redistributing their waveform files):

    DATA/
      IBRH13/                         one folder per station
        IBRH130307111446.EW2  .NS2  .UD2  (.EW1 .NS1 .UD1)   KiK-net ASCII files, several events
        IBRH13_ps.csv                 measured profile: top_m, bottom_m, vs_m_s[, vp_m_s] (or depth_m, vs_m_s)
      FKSH19/ ...
    stations.csv (optional)           station, ps_file, borehole_depth_m

    python scripts/validate_kiknet.py --data ~/KiKnet            # writes ~/KiKnet/results/kiknet_*.csv/.png
    python scripts/validate_kiknet.py --synthetic 4              # self-test on synthetic stations (no NIED data)

Options: --sensor borehole (invert borehole H/V with the sensor depth from stations.csv) or joint (surface and
borehole H/V together: the borehole curve at a known depth fixes the absolute velocities; a surface H/V alone is
unchanged when every thickness and velocity is scaled by the same factor), --window S|S_coda,
--limits wide|table1 (search limits: wide Japanese-site limits, or Table 1 of Pornsopin et al. 2024 by f0 group),
--n-random, --min-events, --snr, --zhu DIR (folder with the HVSR_D_KiK_<station>.txt curves of Zhu et al. 2020,
https://doi.org/10.5880/GFZ.2.1.2020.006: our mean earthquake H/V is compared with theirs as an independent check),
--sbsr (also fit the surface/borehole horizontal spectral ratio of each event pair: it ties the travel time between
the sensors and so the depth of the velocity contrasts; writes kiknet_sbsr.png), --increasing (Vs increases with
depth in every accepted model).
Choose the stations with scripts/select_kiknet_stations.py.

Outputs: kiknet_vs30.csv (one row per station; rej_<reason> = surface records rejected for each reason),
kiknet_events.csv (one row per record and sensor: magnitude, distances, P/S picks, window, valid band, the event's
own f0, and status = used or the rejection reason, see REASONS), and the figures kiknet_vs30/profiles/hv.png.

NIED's data policy (https://www.mowlas.bosai.go.jp/policy/guideline/) counts data derived from its records as its
data and prohibits redistribution: results go to DATA/results by default, and kiknet_* outputs are git-ignored.
Publications: acknowledge NIED K-NET, KiK-net (https://doi.org/10.17598/NIED.0004) and send NIED a copy.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import tempfile
from dataclasses import replace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from seismoanalytic.hvsr import (HVSRConfig, compare_curves, curve_stats, ehvsr_curves, site_stats,  # noqa: E402
                                 spectral_ratio)
from seismoanalytic.inversion import (TABLE1_PORNSOPIN2024, InvConfig, _ko_operator, forward_hv,  # noqa: E402
                                      forward_sbsr, group_for, nehrp, run_inversion, run_pooled, tf_vertical, vs30_of,
                                      vs30_summary, widen_vs30)
from seismoanalytic.io import read_obspy_files  # noqa: E402
from seismoanalytic.kiknet import (WIDE_BOUNDS, wide_bounds, profile_steps, read_ps_log, read_zhu_hvsr,  # noqa: E402
                                   vs30_from_profile, write_nied_ascii)
from seismoanalytic.picking import origin_is_rounded, record_arrivals, theoretical_ps  # noqa: E402,F401

NIED_EXT = re.compile(r"\.(NS|EW|UD)[12]?$", re.I)
EHV_CFG = HVSRConfig(noise_min_s=5.0, p_pad_s=1.0, edge_s=0.5, s_min_s=10.0, min_curves=1)


def inside_repo(path: str) -> bool:
    p = os.path.realpath(path)
    return p == REPO or p.startswith(REPO + os.sep)


def count_true(s: pd.Series) -> int:
    """Number of True values. A column that also had empty rows (stations without a result) has object dtype
    holding numpy booleans, and summing those gives a logical OR (True = 1) instead of a count."""
    return int(sum(bool(v) for v in s if isinstance(v, (bool, np.bool_))))


# ---------------------------------------------------------------- reading a station
def station_dirs(data: str) -> dict:
    """{station: [files]} from one folder per station, or from a flat folder (grouped by the station code that
    starts the KiK-net file names)."""
    out = {}
    for root, _, files in os.walk(data):
        for f in files:
            if NIED_EXT.search(f):
                sta = re.match(r"[A-Z]{4}\d{2}", f.upper())
                out.setdefault(sta.group(0) if sta else os.path.basename(root), []).append(os.path.join(root, f))
    return out


def find_ps_file(data: str, sta: str, table: pd.DataFrame | None):
    if table is not None and sta in set(table["station"]):
        f = table.loc[table["station"] == sta, "ps_file"].iloc[0]
        if isinstance(f, str) and f:
            return f if os.path.isabs(f) else os.path.join(data, f)
    cands = [p for p in glob.glob(os.path.join(data, "**", f"*{sta}*"), recursive=True)
             if p.lower().endswith((".csv", ".txt", ".dat", ".tsv"))
             and not os.path.basename(p).upper().startswith("HVSR_")          # Zhu et al. H/V curves
             and re.search(r"soil|ps|log|profile|vs", os.path.basename(p), re.I)]
    rank = lambda p: (0 if re.search(r"soil", os.path.basename(p), re.I) else 1, len(p))  # noqa: E731
    return sorted(cands, key=rank)[0] if cands else None


def find_zhu_curve(zhu_dir: str | None, sta: str):
    """Zhu et al. (2020) earthquake H/V of a station (HVSR_D_KiK_<sta>.txt or HVSR_D_K_<sta>.txt), or None."""
    if not zhu_dir:
        return None
    for p in sorted(glob.glob(os.path.join(zhu_dir, "**", f"HVSR_D_*_{sta}.txt"), recursive=True)):
        return read_zhu_hvsr(open(p, encoding="utf-8", errors="replace").read())
    return None


LATE_PICK_FRAC = 0.6     # an automatic P pick later than this fraction of the record is taken as a pick on noise


def arrival_times(rec):
    """(P, S, how, iasp91_note): see seismoanalytic.picking.record_arrivals (header origins rounded to the minute
    get P picked on the record and S = P + iasp91 S-P)."""
    return record_arrivals(rec)


MIN_VALID_FREQS = 10      # an event's curve is used only with more than this many valid frequencies

# rejection reasons of the per-event report, in the order they are tested
REASONS = {"no_pair": "surface/borehole ratio: no borehole record of the same event",
           "late_start": "record starts after the P predicted from a header origin with seconds (late trigger)",
           "late_pick": f"automatic P pick in the last {100 - 100 * LATE_PICK_FRAC:.0f} % of the record (picked noise)",
           "no_ps": "no P/S time (header and automatic picks failed)",
           "short_noise": "pre-P noise window too short",
           "short_window": "S window too short",
           "low_snr": "spectral SNR below the threshold almost everywhere",
           "narrow_band": f"too few valid frequencies (<= {MIN_VALID_FREQS})",
           "fdwra": "f0 outside the station mean ± n·σ_ln (FDWRA, Cox et al. 2020)"}


def _epi_km(m: dict) -> float:
    try:
        from obspy.geodetics import gps2dist_azimuth
        return gps2dist_azimuth(m["ev_lat"], m["ev_lon"], m["sta_lat"], m["sta_lon"])[0] / 1000.0
    except (KeyError, TypeError, ValueError, ImportError):
        return np.nan


def _event_row(r, position: str) -> dict:
    m = r.meta
    epi = _epi_km(m)
    dep = float(m["ev_depth_km"]) if "ev_depth_km" in m else np.nan
    return dict(station=r.station, position=position, record=r.starttime, origin=m.get("origin", ""),
                mag=m.get("mag", np.nan), ev_depth_km=dep, epi_km=epi, hypo_km=float(np.hypot(epi, dep)),
                files=";".join(os.path.basename(s) for s in r.source if s))


def station_curve(files: list, position: str, window: str, cfg: HVSRConfig):
    """EHVSR curves of one station and sensor. Returns (records, curves, window lengths, notes, events): `events`
    holds one dict per record with its status ('used' or a key of REASONS) and the values behind it; the
    i-th 'used' event belongs to curves[i]."""
    recs = [r for r in read_obspy_files(files) if r.position == position]
    curves, wins, notes, events = [], [], [], []
    for r in recs:
        ev = _event_row(r, position)
        events.append(ev)
        tp, ts, how, inote = arrival_times(r)
        ev.update(pick=how, iasp91_note=inote, tp_s=tp, ts_s=ts,
                  s_minus_p_s=(ts - tp) if tp is not None else np.nan, record_s=round(r.duration, 1))
        late = tp is not None and how.startswith("auto") and tp > LATE_PICK_FRAC * r.duration
        if tp is None or late:
            status = ("late_start" if inote.startswith("P predicted before") else
                      "late_pick" if late else "no_ps")
            ev.update(status=status, detail="; ".join(x for x in (inote, how if late else "") if x) or how)
            notes.append(f"{r.label}: {ev['detail']}")
            continue
        ev["noise_s"] = round(tp - cfg.p_pad_s - cfg.edge_s, 1)
        c, info = ehvsr_curves(r.data, r.fs, tp, ts, cfg)
        ev.update(window_s=info.get(f"{window}_win_s", np.nan), band_Hz=info.get(f"{window}_band_Hz", ""))
        n_valid = int(np.isfinite(c[window]).sum()) if window in c else 0
        ev["n_valid_freqs"] = n_valid
        if window in c and n_valid > MIN_VALID_FREQS:
            ev.update(status="used", detail="")
            curves.append(c[window])
            wins.append(info.get(f"{window}_win_s", np.nan))
            continue
        why = info.get("note") or info.get(f"{window}_note") or f"only {n_valid} valid frequencies"
        status = ("short_noise" if info.get("note") else
                  "short_window" if "window only" in why else
                  "low_snr" if "SNR" in why else "narrow_band")
        ev.update(status=status, detail=why)
        notes.append(f"{r.label}: {why}")
    return recs, curves, wins, notes, events


def station_sbsr(files: list, window: str, cfg: HVSRConfig, tol_s: float = 2.0):
    """Surface/borehole horizontal spectral ratio of every event recorded by both sensors (records paired by start
    time). Returns (ratio curves, window lengths, events) with one event row per pair (position 'sbsr')."""
    recs = read_obspy_files(files)
    bh = [r for r in recs if r.position == "borehole"]
    curves, wins, events = [], [], []
    from obspy import UTCDateTime
    for s in (r for r in recs if r.position == "surface"):
        b = next((r for r in bh if abs(UTCDateTime(r.t0) - UTCDateTime(s.t0)) <= tol_s and r.fs == s.fs), None)
        ev = _event_row(s, "sbsr")
        events.append(ev)
        if b is None:
            ev.update(status="no_pair", detail="no borehole record of this event")
            continue
        ts_ = arrival_times(s)
        tb_ = arrival_times(b)
        late = any(t[0] is not None and t[2].startswith("auto") and t[0] > LATE_PICK_FRAC * r.duration
                   for t, r in ((ts_, s), (tb_, b)))
        if ts_[0] is None or tb_[0] is None or late:
            ev.update(status="no_ps", detail="P/S missing or picked late on one sensor")
            continue
        n = min(s.n, b.n)
        r_, info = spectral_ratio({c: s.data[c][:n] for c in "ENZ"}, {c: b.data[c][:n] for c in "ENZ"}, s.fs,
                                  ts_[:2], tb_[:2], cfg, window)
        ev.update(pick=ts_[2], window_s=info.get("win_s", np.nan), band_Hz=info.get("band_Hz", ""),
                  n_valid_freqs=info.get("n_valid", 0))
        if r_ is None or info.get("n_valid", 0) <= MIN_VALID_FREQS:
            why = info.get("note") or f"only {info.get('n_valid', 0)} valid frequencies"
            ev.update(status="short_noise" if "noise" in why else "short_window" if "window" in why else
                      "low_snr" if "SNR" in why else "narrow_band", detail=why)
            continue
        ev.update(status="used", detail="")
        curves.append(r_)
        wins.append(info["win_s"])
    return curves, wins, events


def mark_fdwra(events: list, detail: dict) -> None:
    """Add each used event's own f0 and A0 (searched as in site_stats) and flag the curves FDWRA removed."""
    used = [e for e in events if e["status"] == "used"]
    for e, keep, f0, a0 in zip(used, detail["keep"], detail["curve_f0"], detail["curve_A0"]):
        e.update(event_f0_Hz=f0, event_A0=a0)
        if not keep:
            e.update(status="fdwra", detail=f"event f0 {f0:.2f} Hz")


def rejection_summary(events: pd.DataFrame) -> pd.DataFrame:
    """Records per station and sensor by status: used, then one column per rejection reason."""
    if events.empty:
        return pd.DataFrame()
    t = pd.crosstab([events["station"], events["position"]], events["status"])
    cols = ["used"] + [k for k in REASONS if k in t]
    t = t.reindex(columns=cols, fill_value=0)
    t.insert(0, "records", t.sum(axis=1))
    return t


def log_model(prof: pd.DataFrame) -> dict:
    """The LOGGED profile as a model (1, L) arrays: Vp from the log when given, else from Vs with Poisson's ratio
    0.35 (0.45 for Vs < 300 m/s); density from Vs classes."""
    vs = prof["vs_m_s"].to_numpy(float)
    if "vp_m_s" in prof and np.isfinite(prof["vp_m_s"]).all():
        vp = prof["vp_m_s"].to_numpy(float)
    else:
        nu = np.where(vs < 300, 0.45, 0.35)
        vp = vs * np.sqrt((2 - 2 * nu) / (1 - 2 * nu))
    rho = np.select([vs < 300, vs < 700, vs < 1500], [1700.0, 1900.0, 2100.0], 2400.0)
    h = (prof["bottom_m"] - prof["top_m"]).to_numpy(float)[:-1]
    return dict(h=h[None, :], vs=vs[None, :], vp=vp[None, :], rho=rho[None, :])


def log_sbsr(prof: pd.DataFrame, f: np.ndarray, ko_b: float, z_bh: float, damp=(0.02, 0.005)) -> np.ndarray:
    """Theoretical surface/borehole ratio of the LOGGED profile, smoothed like the data."""
    m = log_model(prof)
    nl = m["h"].shape[1]
    dmp = np.array([damp[0]] * nl + [damp[1]])
    ff, W = _ko_operator(tuple(np.round(f, 10)), float(ko_b)) if ko_b else (f, None)
    t0 = tf_vertical(m["h"], m["vs"], m["rho"], dmp, ff, 0.0)
    tb = tf_vertical(m["h"], m["vs"], m["rho"], dmp, ff, z_bh)
    if W is not None:
        t0, tb = t0 @ W.T, tb @ W.T
    return (t0 / tb)[0]


def log_hv(prof: pd.DataFrame, f: np.ndarray, ko_b: float, z: float = 0.0, damp=(0.02, 0.005)) -> np.ndarray:
    """Theoretical earthquake H/V (Kawase et al. 2011) of the LOGGED profile (log_model), smoothed like the data."""
    m = log_model(prof)
    h, vs, vp, rho = m["h"][0], m["vs"][0], m["vp"][0], m["rho"][0]
    dmp = np.array([damp[0]] * len(h) + [damp[1]])
    ff, W = _ko_operator(tuple(np.round(f, 10)), float(ko_b)) if ko_b else (f, np.eye(len(f)))
    ts = tf_vertical(h[None, :], vs[None, :], rho[None, :], dmp, ff, z)
    tp = tf_vertical(h[None, :], vp[None, :], rho[None, :], dmp, ff, z)
    return (np.sqrt(vp[-1] / vs[-1]) * ts / tp)[0] @ W.T


def vs_percentiles(model_sets, zmax: float, n_max: int = 2000, seed: int = 0):
    """P16, P50, P84 of Vs(z) over the accepted models: a models dict or a list of (models, weight) (pooled
    parametrisations with different numbers of layers; each set contributes in proportion to its weight)."""
    if isinstance(model_sets, dict):
        model_sets = [(model_sets, 1.0)]
    z = np.linspace(0, zmax, 241)
    rng = np.random.default_rng(seed)
    vals = []
    for models, wgt in model_sets:
        h, vs = models["h"], models["vs"]
        k = rng.choice(len(h), max(1, int(round(n_max * wgt))), replace=len(h) < n_max * wgt)
        h, vs = h[k], vs[k]
        tops = np.concatenate([np.zeros((len(h), 1)), np.cumsum(h, axis=1)], axis=1)
        idx = (z[None, :, None] >= tops[:, None, :]).sum(axis=2) - 1
        vals.append(np.take_along_axis(vs, idx, axis=1))
    return z, np.percentile(np.concatenate(vals), [16, 50, 84], axis=0)


# ---------------------------------------------------------------- the validation
def run(data: str, out: str, sensor: str = "surface", window: str = "S_coda", limits: str = "wide",
        n_random: int = 20000, min_events: int = 3, snr: float = 5.0, stations_csv: str | None = None,
        make_figures: bool = True, verbose: bool = True, zhu_dir: str | None = None, sbsr: bool = False,
        increasing: bool = False, layers=(3,), sigma_model: float = 0.0, accept_tol: float = 0.10,
        tols=(0.1, 0.25, 0.5, 1.0), vs30_sigma: float = 0.0) -> pd.DataFrame:
    """sbsr: also fit the surface/borehole horizontal spectral ratio (needs borehole_depth_m in stations.csv).
    increasing: accept only models whose Vs increases with depth.
    layers: numbers of layers over the half-space; several (e.g. (3, 4, 5)) are inverted and pooled (run_pooled).
    sigma_model: ln-error of the 1-D forward model, added in quadrature to the data sigma (widens the accepted set
    where the site is not 1-D).
    accept_tol: models within (1 + accept_tol) x the best misfit are accepted (main result).
    tols: further tolerances whose coverage is reported in the same run (calibration of accept_tol).
    vs30_sigma: lognormal Vs30 model error added to the inversion range (widen_vs30); the main percentiles, NEHRP
    class and probabilities then include it, and the inversion-only percentiles are kept as vs30_inv_*."""
    tols = tuple(float(t) for t in tols)
    layers = tuple(int(n) for n in layers)
    if limits != "wide" and layers != (3,):
        raise SystemExit("--layers other than 3 needs --limits wide (Table 1 of Pornsopin et al. has 3 layers)")
    if inside_repo(data):
        raise SystemExit(f"{data} is inside the repository. Keep NIED data outside it (no redistribution).")
    table = pd.read_csv(stations_csv) if stations_csv else None
    cfg = replace(EHV_CFG, snr_min=snr)
    rows, prof, events = [], [], []
    for sta, files in sorted(station_dirs(data).items()):
        row = dict(station=sta)
        ps_file = find_ps_file(data, sta, table)
        if ps_file is None:
            row["note"] = "no PS-logging profile found"
            rows.append(row)
            continue
        log = read_ps_log(open(ps_file, encoding="utf-8", errors="replace").read(), ps_file)
        vs30_log, extrap, covered = vs30_from_profile(log)
        z_bh = None
        if sensor in ("borehole", "joint") or sbsr:
            if table is None or "borehole_depth_m" not in table or sta not in set(table["station"]):
                row["note"] = "borehole depth missing in stations.csv"
                rows.append(row)
                continue
            z_bh = float(table.loc[table["station"] == sta, "borehole_depth_m"].iloc[0])
        z_sensor = z_bh if sensor == "borehole" else 0.0
        recs, curves, wins, notes, ev = station_curve(files, "borehole" if sensor == "borehole" else "surface",
                                                      window, cfg)
        events += ev
        row.update(vs30_log=vs30_log, log_depth_m=covered, log_extrapolated=extrap, nehrp_log=nehrp(vs30_log),
                   n_records=len(recs), n_events=len(curves))
        if len(curves) < min_events:
            row["note"] = f"only {len(curves)} usable event(s) (need {min_events}); " + "; ".join(notes[:3])
            rows.append(row)
            continue
        res = site_stats(curves, float(np.nanmean(wins)), replace(cfg, min_curves=min(cfg.min_curves, len(curves))))
        if res is None:
            row["note"] = "no finite mean curve"
            rows.append(row)
            continue
        s, d = res
        mark_fdwra(ev, d)
        row["n_kept"] = s["n_kept"]
        f0 = s["f0_Hz"] if np.isfinite(s["f0_Hz"]) else s["f_max_Hz"]
        bounds = wide_bounds(layers[0]) if limits == "wide" else TABLE1_PORNSOPIN2024[group_for(f0)]
        icfg = InvConfig(bounds=bounds, sensor_z=z_sensor, n_random=n_random, ko_b=cfg.ko_b,
                         force_increasing_vs=increasing, sigma_model=sigma_model, accept_tol=accept_tol)
        fg = d["freqs"]
        band = (fg >= 0.2) & (fg <= 20) & np.isfinite(d["hv"])
        th = log_hv(log, fg, cfg.ko_b, z_sensor)
        f0_log = float(fg[band][np.argmax(np.where(band, th, -np.inf)[band])])
        extra = None
        if sensor == "joint":
            _, cb, wb, nb, evb = station_curve(files, "borehole", window, cfg)
            events += evb
            if len(cb) < min_events:
                row["note"] = f"joint: only {len(cb)} usable borehole event(s)"
                rows.append(row)
                continue
            rb = site_stats(cb, float(np.nanmean(wb)), replace(cfg, min_curves=min(cfg.min_curves, len(cb))))
            if rb is None:
                row["note"] = "joint: no finite borehole mean curve"
                rows.append(row)
                continue
            sb, db = rb
            mark_fdwra(evb, db)
            row["n_kept_borehole"] = sb["n_kept"]
            f0b = sb["f0_Hz"] if np.isfinite(sb["f0_Hz"]) else sb["f_max_Hz"]
            extra = [(db["freqs"], db["hv"], db["sigma_ln"], f0b, replace(icfg, sensor_z=z_bh))]
            row["n_events_borehole"] = len(cb)
        ratio = None
        if sbsr:
            cr, wr, evr = station_sbsr(files, window, cfg)
            events += evr
            row["n_events_sbsr"] = len(cr)
            if len(cr) >= min_events:
                hv_r, _, _, sd_r, _ = curve_stats(np.array(cr, float), cfg, min(cfg.min_curves, len(cr)))
                if np.isfinite(hv_r).sum() > MIN_VALID_FREQS:
                    th_r = log_sbsr(log, fg, cfg.ko_b, z_bh)
                    ratio = dict(freqs=fg, hv=hv_r, sigma_ln=sd_r, theory=th_r)
                    extra = (extra or []) + [(fg, hv_r, sd_r, f0, replace(icfg, sensor_z=z_bh, kind="sbsr"))]
            if ratio is None:
                row["note"] = f"surface/borehole ratio: only {len(cr)} usable event(s); inverted without it"
        if len(layers) > 1:
            inv = run_pooled(d["freqs"], d["hv"], d["sigma_ln"], f0,
                             [replace(icfg, bounds=wide_bounds(n)) for n in layers], extra=extra, tols=tols)
            row["layers_kept"] = " ".join(str(r["n_lay"]) for r in inv["runs"] if r["kept"])
            row["best_n_lay"] = inv["best_n_lay"]
        else:
            inv = run_inversion(d["freqs"], d["hv"], d["sigma_ln"], f0, icfg, extra=extra, tols=tols)
        for t, bt in inv.get("by_tol", {}).items():
            row[f"in_p05_p95_tol{t:g}"] = bt["vs30_p05"] <= vs30_log <= bt["vs30_p95"]
            row[f"in_p16_p84_tol{t:g}"] = bt["vs30_p16"] <= vs30_log <= bt["vs30_p84"]
            row[f"width_tol{t:g}"] = float(np.log(bt["vs30_p95"] / bt["vs30_p05"]))
            row[f"p_logged_tol{t:g}"] = bt["nehrp_share"].get(nehrp(vs30_log), 0.0)
            row[f"median_tol{t:g}"] = bt["vs30_median"]
        row.update(vs30_inv_p05=inv["vs30_p05"], vs30_inv_median=inv["vs30_median"], vs30_inv_p95=inv["vs30_p95"],
                   vs30_sigma=vs30_sigma)
        if vs30_sigma > 0:
            inv = dict(inv, **vs30_summary(widen_vs30(inv["vs30"], vs30_sigma)))
        share = inv["nehrp_share"]
        row["nehrp_probs"] = " ".join(f"{c}:{share[c]:.2f}" for c in share)
        row["p_logged_class"] = share.get(nehrp(vs30_log), 0.0)
        if ratio is not None:
            best = {k: v[[0]] for k, v in inv["models"].items()}
            bcfg = replace(icfg, bounds=wide_bounds(inv.get("best_n_lay", layers[0])) if limits == "wide"
                           else icfg.bounds)
            ratio["best"] = forward_sbsr(best, fg, replace(bcfg, sensor_z=z_bh, kind="sbsr"))[0]
            ratio["z_bh"] = z_bh
        row.update(f0_Hz=f0, f0_log_model_Hz=f0_log, f0_diff_pct=100 * (f0 / f0_log - 1), A0=s["A0"], vs30_median=inv["vs30_median"], vs30_p05=inv["vs30_p05"],
                   vs30_p16=inv["vs30_p16"], vs30_p84=inv["vs30_p84"], vs30_p95=inv["vs30_p95"],
                   vs30_best=inv["vs30_best"], misfit_best=inv["misfit_best"], n_accepted=inv["n_accepted"],
                   nehrp_inverted=inv["nehrp_median"], ratio=inv["vs30_median"] / vs30_log,
                   in_p16_p84=inv["vs30_p16"] <= vs30_log <= inv["vs30_p84"],
                   in_p05_p95=inv["vs30_p05"] <= vs30_log <= inv["vs30_p95"],
                   nehrp_agree=inv["nehrp_median"] == nehrp(vs30_log), limits=limits, sensor=sensor, window=window,
                   sbsr=ratio is not None, increasing=increasing, layers=" ".join(map(str, layers)),
                   sigma_model=sigma_model, accept_tol=accept_tol)
        zhu = find_zhu_curve(zhu_dir, sta)
        if zhu is not None and sensor != "borehole":
            cz = compare_curves(fg, d["hv"], zhu, 0.2, 20.0)
            if cz.get("n", 0) >= 3:
                row.update(f0_zhu_Hz=cz["f0_ref"], f0_vs_zhu_pct=cz["f0_diff_pct"], A0_zhu=cz["A0_ref"],
                           hv_vs_zhu_median_pct=cz["median_abs_diff_pct"])
        rows.append(row)
        prof.append((sta, log, inv, d, row, th, zhu, ratio))
        if verbose:
            print(f"{sta}: {len(curves)} events, f0 {f0:.2f} Hz (log model {f0_log:.2f}), Vs30 log {vs30_log:.0f} | inverted "
                  f"{inv['vs30_median']:.0f} ({inv['vs30_p16']:.0f}-{inv['vs30_p84']:.0f}) m/s")
    df = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    ev_df = pd.DataFrame(events)
    summ = rejection_summary(ev_df)
    if len(summ):                            # rejected records per reason, surface sensor (or the one inverted)
        pos = "borehole" if sensor == "borehole" else "surface"
        for k in [c for c in summ.columns if c not in ("records", "used")]:
            cnt = summ[k].xs(pos, level="position") if pos in summ.index.get_level_values("position") else None
            if cnt is not None:
                df[f"rej_{k}"] = df["station"].map(cnt).fillna(0).astype(int)
    df.to_csv(os.path.join(out, "kiknet_vs30.csv"), index=False)
    if len(ev_df):
        ev_df.round(3).to_csv(os.path.join(out, "kiknet_events.csv"), index=False)
        if verbose:
            print("\nRecords per station and sensor (details per record in kiknet_events.csv):")
            print(summ.to_string())
            for k, v in REASONS.items():
                if k in summ:
                    print(f"  {k}: {v}")
    ok = df.dropna(subset=["vs30_median"]) if "vs30_median" in df else df.iloc[0:0]
    if verbose and len(ok):
        lr = np.log(ok["ratio"].astype(float))
        print(f"\nf0 against the logged profile's theoretical H/V: median |difference| "
              f"{np.median(np.abs(ok['f0_diff_pct'].astype(float))):.1f} %")
        if "f0_vs_zhu_pct" in ok and ok["f0_vs_zhu_pct"].notna().any():
            z = ok["f0_vs_zhu_pct"].dropna().astype(float)
            print(f"f0 against Zhu et al. (2020) earthquake H/V at {len(z)} stations: median |difference| "
                  f"{np.median(np.abs(z)):.1f} %; curves differ by a median "
                  f"{ok['hv_vs_zhu_median_pct'].dropna().astype(float).median():.1f} %")
        print(f"{len(ok)} stations: median Vs30 ratio (inverted / log) {np.exp(np.median(lr)):.3f}, "
              f"RMS ln-error {np.sqrt(np.mean(lr ** 2)):.3f}, logged Vs30 inside P16-P84 at "
              f"{count_true(ok['in_p16_p84'])}, inside P5-P95 at {count_true(ok['in_p05_p95'])}; same NEHRP class "
              f"at {count_true(ok['nehrp_agree'])} of {len(ok)}.")
        print(f"Mean probability given to the logged NEHRP class: {ok['p_logged_class'].astype(float).mean():.2f} "
              f"(1 = always right and certain); median P5-P95 width "
              f"{np.median(np.log(ok['vs30_p95'].astype(float) / ok['vs30_p05'].astype(float))):.2f} in ln units.")
        if tols:
            print("\nCalibration of the acceptance tolerance (same search, different acceptance):")
            print("  tol   inside P16-P84   inside P5-P95   median width (ln)   mean P(logged class)   RMS ln-err")
            for t in tols:
                c5, c16 = f"in_p05_p95_tol{t:g}", f"in_p16_p84_tol{t:g}"
                if c5 not in ok:
                    continue
                lt = np.log(ok[f"median_tol{t:g}"].astype(float) / ok["vs30_log"].astype(float))
                print(f"  {t:<5g} {count_true(ok[c16]):>8} / {len(ok):<6} {count_true(ok[c5]):>7} / {len(ok):<6} "
                      f"{ok[f'width_tol{t:g}'].astype(float).median():>12.2f} "
                      f"{ok[f'p_logged_tol{t:g}'].astype(float).mean():>20.2f} {np.sqrt(np.mean(lt ** 2)):>14.3f}")
    if make_figures and len(ok):
        figures(ok, prof, out)
    return df


def figures(ok: pd.DataFrame, prof: list, out: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    x, y = ok["vs30_log"].astype(float), ok["vs30_median"].astype(float)
    lo = np.vstack([y - ok["vs30_p16"].astype(float), ok["vs30_p84"].astype(float) - y])
    ax.errorbar(x, y, yerr=lo, fmt="o", color="k", ecolor="0.4", capsize=3, label="inverted median, P16–P84")
    ax.errorbar(x, y, yerr=np.vstack([y - ok["vs30_p05"].astype(float), ok["vs30_p95"].astype(float) - y]),
                fmt="none", ecolor="0.8", lw=4, zorder=0, label="P5–P95")
    for _, r in ok.iterrows():
        ax.annotate(r["station"], (r["vs30_log"], r["vs30_median"]), fontsize=7, xytext=(4, 3),
                    textcoords="offset points")
    v = np.array([min(x.min(), ok["vs30_p05"].min()) * 0.8, max(x.max(), ok["vs30_p95"].max()) * 1.2])
    ax.plot(v, v, "k-", lw=0.8, label="1:1")
    ax.plot(v, v * 1.2, "k--", lw=0.6, label="±20 %")
    ax.plot(v, v / 1.2, "k--", lw=0.6)
    for b in (180, 360, 760, 1500):
        ax.axvline(b, color="0.85", lw=0.6)
        ax.axhline(b, color="0.85", lw=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*v)
    ax.set_ylim(*v)
    ax.set_xlabel("Vs30 from PS logging (m/s)")
    ax.set_ylabel("Vs30 from EHVSR inversion (m/s)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "kiknet_vs30.png"), dpi=150)

    n = len(prof)
    cols = min(n, 4)
    rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(3.0 * cols, 3.6 * rws), squeeze=False)
    for ax, (sta, log, inv, d, row, _, _, _) in zip(axs.flat, prof):
        z, (p16, p50, p84) = vs_percentiles(inv.get("model_sets") or [(inv["models"], 1.0)], 60.0)
        ax.fill_betweenx(z, p16, p84, color="#f4c542", alpha=0.6, label="inverted P16–P84")
        ax.plot(p50, z, color="#b8860b", lw=1.2, label="inverted median")
        zl, vl = profile_steps(log, 60.0)
        ax.plot(vl, zl, "k-", lw=1.8, label="PS logging")
        ax.axhline(30, color="0.5", lw=0.6, ls=":")
        ax.invert_yaxis()
        ax.set_title(f"{sta}: Vs30 {row['vs30_log']:.0f} / {row['vs30_median']:.0f} m/s", fontsize=8)
        ax.set_xlabel("Vs (m/s)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axs.flat[n:]:
        ax.axis("off")
    axs[0][0].set_ylabel("Depth (m)", fontsize=8)
    axs[0][0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "kiknet_profiles.png"), dpi=150)

    fig, axs = plt.subplots(rws, cols, figsize=(3.0 * cols, 2.8 * rws), squeeze=False)
    for ax, (sta, log, inv, d, row, th, zhu, _) in zip(axs.flat, prof):
        f, hv, sg = d["freqs"], d["hv"], d["sigma_ln"]
        ax.fill_between(f, hv * np.exp(-sg), hv * np.exp(sg), color="0.85", lw=0)
        ax.plot(f, hv, "k-", lw=1.4, label="this study (mean ± σ)")
        ax.plot(f, th, color="#c0392b", lw=1.0, ls="--", label="logged profile (theory)")
        if zhu is not None:
            ax.plot(zhu["freq"], zhu["hv"], color="#2471a3", lw=1.0, label="Zhu et al. (2020)")
        ax.axvline(row["f0_Hz"], color="k", lw=0.5, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(0.2, 20)
        ax.set_title(f"{sta}: f0 {row['f0_Hz']:.2f} Hz", fontsize=8)
        ax.set_xlabel("Frequency (Hz)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axs.flat[n:]:
        ax.axis("off")
    axs[0][0].set_ylabel("H/V", fontsize=8)
    axs[0][0].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "kiknet_hv.png"), dpi=150)

    rat = [p for p in prof if p[7] is not None]
    if rat:
        n = len(rat)
        cols = min(n, 4)
        rws = int(np.ceil(n / cols))
        fig, axs = plt.subplots(rws, cols, figsize=(3.0 * cols, 2.8 * rws), squeeze=False)
        for ax, (sta, _, _, _, row, _, _, r) in zip(axs.flat, rat):
            f, hv, sg = r["freqs"], r["hv"], r["sigma_ln"]
            ax.fill_between(f, hv * np.exp(-sg), hv * np.exp(sg), color="0.85", lw=0)
            ax.plot(f, hv, "k-", lw=1.4, label="observed (mean ± σ)")
            ax.plot(f, r["theory"], color="#c0392b", lw=1.0, ls="--", label="logged profile (theory)")
            ax.plot(f, r["best"], color="#b8860b", lw=1.0, label="best inverted model")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.2, 20)
            ax.set_title(f"{sta}: surface / borehole ({r['z_bh']:.0f} m)", fontsize=8)
            ax.set_xlabel("Frequency (Hz)", fontsize=8)
            ax.tick_params(labelsize=7)
        for ax in axs.flat[n:]:
            ax.axis("off")
        axs[0][0].set_ylabel("Spectral ratio", fontsize=8)
        axs[0][0].legend(fontsize=6, loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "kiknet_sbsr.png"), dpi=150)


# ---------------------------------------------------------------- synthetic self-test (no NIED data needed)
SYN_MODELS = [  # h (3), vs (4), rho (4), nu (4): a soft-soil, a stiff-soil and a weathered-rock site, ...
    dict(h=[6, 14, 40], vs=[140, 260, 520, 1400], rho=[1700, 1850, 2000, 2300], nu=[0.45, 0.42, 0.35, 0.3]),
    dict(h=[4, 10, 30], vs=[220, 380, 700, 1800], rho=[1800, 1900, 2100, 2400], nu=[0.42, 0.38, 0.33, 0.28]),
    dict(h=[3, 8, 25], vs=[350, 600, 1100, 2300], rho=[1900, 2000, 2200, 2500], nu=[0.38, 0.35, 0.3, 0.27]),
    dict(h=[10, 20, 60], vs=[110, 200, 380, 900], rho=[1600, 1750, 1900, 2200], nu=[0.47, 0.45, 0.4, 0.33]),
]


def _model_arrays(m):
    a = {k: np.array([m[k]], float) for k in ("h", "vs", "rho", "nu")}
    a["vp"] = a["vs"] * np.sqrt((2 - 2 * a["nu"]) / (1 - 2 * a["nu"]))
    return a


def make_synthetic(folder: str, n_stations: int = 3, events: int = 3, seed: int = 1) -> None:
    """Synthetic KiK-net stations with known profiles: S waves whose H/V spectrum is the forward-model H/V of the
    true profile (random phases), written as NIED ASCII files, plus each station's 'PS log' (the true profile)."""
    from obspy import UTCDateTime
    rng = np.random.default_rng(seed)
    fs, dur = 100.0, 120.0
    n = int(fs * dur)
    f = np.fft.rfftfreq(n, 1 / fs)
    for k in range(n_stations):
        m = SYN_MODELS[k % len(SYN_MODELS)]
        a = _model_arrays(m)
        sta = f"SYNT{k + 1:02d}"
        sdir = os.path.join(folder, sta)
        os.makedirs(sdir, exist_ok=True)
        tops = np.concatenate([[0], np.cumsum(m["h"])])
        pd.DataFrame({"top_m": tops, "bottom_m": list(np.cumsum(m["h"])) + [np.nan], "vs_m_s": m["vs"],
                      "vp_m_s": a["vp"][0]}).to_csv(os.path.join(sdir, f"{sta}_ps.csv"), index=False)
        with open(os.path.join(folder, "stations.csv"), "a") as fh:
            if k == 0:
                fh.write("station,ps_file,borehole_depth_m\n")
            fh.write(f"{sta},{sta}/{sta}_ps.csv,100\n")
        sta_lat, sta_lon = 36.0 + 0.2 * k, 140.0
        for e in range(events):
            ev_lat, ev_lon, dep = sta_lat + rng.uniform(0.3, 0.8), sta_lon + rng.uniform(0.3, 0.8), rng.uniform(10, 50)
            origin = UTCDateTime(2020, 1, 1 + k, 3 + e, 0, int(rng.integers(5, 55)))   # UTC, true origin
            t = theoretical_ps(str(origin), str(origin), ev_lat, ev_lon, dep, sta_lat, sta_lon)
            start = origin + t["P"] - 15.0                 # like KiK-net: the record starts ~15 s before P
            tp, ts = 15.0, 15.0 + t["S"] - t["P"]
            for pos, z in (("surface", 0.0), ("borehole", 100.0)):
                # horizontal = S transfer function, vertical = P transfer function at the sensor depth (scaled so
                # that H/V is the Kawase et al. 2011 H/V): then both the H/V and the surface/borehole ratio are exact
                tfs, tfp = np.ones_like(f), np.ones_like(f)
                pos_f = f > 0
                damp = InvConfig().damp
                tfs[pos_f] = tf_vertical(a["h"], a["vs"], a["rho"], damp, f[pos_f], z)[0]
                tfp[pos_f] = tf_vertical(a["h"], a["vp"], a["rho"], damp, f[pos_f], z)[0]
                tfs *= np.sqrt(a["vp"][0, -1] / a["vs"][0, -1])
                shape = np.where((f > 0.1) & (f < 30), 1.0, 0.0) * np.exp(-(f / 25.0) ** 4)
                env = np.where(np.arange(n) / fs >= ts, np.exp(-np.clip(np.arange(n) / fs - ts, 0, None) / 15), 0)
                comp = {}
                for c, gain in (("Z", tfp), ("E", tfs), ("N", tfs)):
                    ph = np.exp(2j * np.pi * rng.random(len(f)))
                    comp[c] = np.fft.irfft(shape * gain * ph, n) * env * 2.0
                pwin = (np.arange(n) / fs >= tp) & (np.arange(n) / fs < ts)
                for c, amp in (("Z", 0.02), ("E", 0.006), ("N", 0.006)):
                    comp[c] = comp[c] + pwin * rng.standard_normal(n) * amp
                    comp[c] = comp[c] + rng.standard_normal(n) * 1e-5
                jst_rec = (start + 15 + 9 * 3600).strftime("%Y/%m/%d %H:%M:%S")
                jst_org = (origin + 9 * 3600).strftime("%Y/%m/%d %H:%M:00")   # NIED headers: whole minute
                base = (start + 15 + 9 * 3600).strftime("%y%m%d%H%M")
                for c, d0 in (("N", 1), ("E", 2), ("Z", 3)):
                    dirn = d0 + (3 if pos == "surface" else 0)
                    ext = {"N": "NS", "E": "EW", "Z": "UD"}[c] + ("2" if pos == "surface" else "1")
                    write_nied_ascii(os.path.join(sdir, f"{sta}{base}.{ext}"), comp[c], fs, dirn, sta, sta_lat,
                                     sta_lon, jst_rec, jst_org, ev_lat, ev_lon, dep, 4.8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", help="folder with one sub-folder per KiK-net station (outside this repository)")
    ap.add_argument("--stations", default=None, help="optional CSV: station, ps_file, borehole_depth_m")
    ap.add_argument("--out", default=None,
                    help="results folder; default DATA/results. NIED counts derived data (H/V curves, Vs30 per "
                         "station) as its data too: keep results outside this repository unless NIED agrees")
    ap.add_argument("--sensor", choices=("surface", "borehole", "joint"), default="surface",
                    help="joint = surface and borehole H/V inverted together (needs borehole_depth_m)")
    ap.add_argument("--window", choices=("S", "S_coda"), default="S_coda")
    ap.add_argument("--limits", choices=("wide", "table1"), default="wide")
    ap.add_argument("--n-random", type=int, default=20000)
    ap.add_argument("--min-events", type=int, default=3)
    ap.add_argument("--snr", type=float, default=5.0)
    ap.add_argument("--zhu", default=None, metavar="DIR",
                    help="folder with Zhu et al. (2020) HVSR_D_KiK_<station>.txt curves, for an independent f0 check")
    ap.add_argument("--layers", default="3",
                    help="layers over the half-space, e.g. 3,4,5 to invert and pool several (needs --limits wide)")
    ap.add_argument("--sigma-model", type=float, default=0.0,
                    help="ln-error of the 1-D forward model added to the data sigma, e.g. 0.2 (default 0)")
    ap.add_argument("--accept-tol", type=float, default=0.10,
                    help="accept models within (1 + this) x the best misfit (default 0.10)")
    ap.add_argument("--tols", default="0.1,0.25,0.5,1.0",
                    help="further acceptance tolerances whose coverage is reported (calibration)")
    ap.add_argument("--vs30-sigma", type=float, default=0.0,
                    help="Vs30 model error (ln units) added to the inversion range; calibrated on 12 KiK-net sites "
                         "(Nov 2026): 0.30 with --sensor joint --sbsr, 0.40 with --sensor surface")
    ap.add_argument("--sbsr", action="store_true",
                    help="also fit the surface/borehole spectral ratio (needs borehole_depth_m in stations.csv)")
    ap.add_argument("--increasing", action="store_true", help="accept only models with Vs increasing with depth")
    ap.add_argument("--synthetic", type=int, default=0, metavar="N",
                    help="self-test: make N synthetic stations in a temporary folder and run on them")
    args = ap.parse_args()
    if args.synthetic:
        tmp = tempfile.mkdtemp(prefix="kiknet_synthetic_")
        make_synthetic(tmp, args.synthetic)
        out = args.out or os.path.join(tmp, "results")
        print(f"synthetic stations in {tmp}; results in {out}")
        run(tmp, out, args.sensor, args.window, args.limits, args.n_random, args.min_events, args.snr,
            os.path.join(tmp, "stations.csv"), sbsr=args.sbsr, increasing=args.increasing,
            layers=[int(x) for x in args.layers.split(",")], sigma_model=args.sigma_model,
            accept_tol=args.accept_tol, tols=[float(x) for x in args.tols.split(",") if x],
            vs30_sigma=args.vs30_sigma)
        return
    if not args.data:
        ap.error("--data is required (or --synthetic N)")
    out = args.out or os.path.join(args.data, "results")
    if inside_repo(out):
        print(f"Note: {out} is inside the repository. NIED's data policy covers derived data; do not commit these "
              "results unless NIED has agreed (they are excluded by .gitignore).")
    run(args.data, out, args.sensor, args.window, args.limits, args.n_random, args.min_events, args.snr,
        args.stations, zhu_dir=args.zhu, sbsr=args.sbsr, increasing=args.increasing,
        layers=[int(x) for x in args.layers.split(",")], sigma_model=args.sigma_model,
            accept_tol=args.accept_tol, tols=[float(x) for x in args.tols.split(",") if x],
            vs30_sigma=args.vs30_sigma)


if __name__ == "__main__":
    main()
