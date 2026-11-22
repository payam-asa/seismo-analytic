"""Seismo Analytic web app. Run with `seismoanalytic app` or, from the repository, `streamlit run app.py`."""
from __future__ import annotations

import io
import json
import re
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from seismoanalytic import __version__
from seismoanalytic.hvsr import (H_COMBINE, HVSRConfig, azimuthal_stats, depth_from_f0, diffuse_field_hv, ehvsr_curves,
                                 geopsy_hv_text, mhvsr_azimuthal, mhvsr_curves, noise_window_starts,
                                 power_ratio_hv, read_geopsy_hv, site_stats, stalta_bad,
                                 compare_curves)
from seismoanalytic.intensity import (G as G_ACC, arias_buildup, asi, default_periods, horizontal_spectra,
                                      housner_si, response_spectra, time_domain_ims)
from seismoanalytic.io import read_any
from seismoanalytic.motion import QUANTITIES, horizontal_measures, motion, recorded_quantity, units
from seismoanalytic.picking import _band, find_events, pick_ps
from seismoanalytic.processing import default_band, process
from seismoanalytic.inversion import (NEHRP, TABLE1_PORNSOPIN2024, InvConfig, envelope, model_hv, group_for,
                                      run_inversion, run_pooled, step_profile, vs30_of, vs30_summary, widen_vs30)
from seismoanalytic.kiknet import wide_bounds
from seismoanalytic.settings import apply_settings, settings_json
from seismoanalytic.spatial import local_xy_km, spatial_f0, voronoi_raster, voronoi_weights
from seismoanalytic.spectra import (SMOOTHERS, TAPERS, fourier, log_grid, smooth_spectrum, smoothed_spectra,
                                    taper_window, thin_loglog)
from seismoanalytic.synthetic import noise_with_resonance

st.set_page_config(page_title="Seismo Analytic", page_icon="〰️", layout="wide")
COLORS = {"E": "#1f77b4", "N": "#2ca02c", "Z": "#d62728"}
COMP_NAMES = {"N": "North-South", "E": "East-West", "Z": "Z (Vertical)"}
MOTION_COLORS = {"acceleration": "#222222", "velocity": "#1f4fd1", "displacement": "#d62728"}
INV_METHODS = ["Validated: 3, 4 and 5 layers pooled, wide limits, Vs30 model error (tested on 20 KiK-net sites)",
               "Custom limits: one parametrisation (Thailand Table 1, wide, or your own / MASW-constrained)"]
INV_LAYERS = (3, 4, 5)
NIED_FILE = re.compile(r"\.(EW|NS|UD)[12]?$", re.I)   # K-NET / KiK-net ASCII (triggered records)
SOFT_P16 = 400.0     # m/s: the 68 % range reaches soft soil -> soft-site warning (KiK-net step-5 finding)
STIFF_MEDIAN = 600.0  # m/s: possibly rock -> class-B underestimate note (KiK-net step-5 finding)


def chart(where, fig) -> None:
    """Show a Plotly figure. Light mode: Streamlit's usual chart style. Dark mode: the figure gets a white
    background (like a figure in a paper), because its curves, labels and reference lines are drawn in black and
    grey, which would vanish on Streamlit's dark chart theme."""
    try:
        dark = st.context.theme.type == "dark"
    except AttributeError:                      # older Streamlit: no theme information
        dark = False
    if dark:
        fig.update_layout(template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                          font_color="#262730")
        where.plotly_chart(fig, width="stretch", theme=None)
    else:
        where.plotly_chart(fig, width="stretch")


def surface_default(recs) -> list:
    """Default record selection: all records, but only the surface ones when KiK-net surface and borehole
    records of the same upload are both present (one H/V curve must come from one sensor)."""
    pos = [getattr(r, "position", "") for r in recs]
    if "surface" in pos and "borehole" in pos:
        return [i for i, p in enumerate(pos) if p != "borehole"]
    return list(range(len(recs)))


def limits_table(b: dict) -> pd.DataFrame:
    """Search limits as an editable table: one row per layer plus the half-space."""
    n = len(b["h"])
    return pd.DataFrame({"layer": [str(j + 1) for j in range(n)] + ["half-space"],
                         "h_min (m)": [r[0] for r in b["h"]] + [None], "h_max (m)": [r[1] for r in b["h"]] + [None],
                         "Vs_min (m/s)": [r[0] for r in b["vs"]], "Vs_max (m/s)": [r[1] for r in b["vs"]],
                         "rho_min (kg/m³)": [r[0] for r in b["rho"]], "rho_max (kg/m³)": [r[1] for r in b["rho"]]})


# ------------------------------------------------------------------ data loading
@st.cache_data(show_spinner="Reading files…")
def load_uploaded(payload: tuple, fs_text: float | None):
    notes = []
    return read_any(list(payload), fs_text, notes), notes


@st.cache_data
def load_demo(f0: float, a0: float, minutes: int):
    return [noise_with_resonance(f0=f0, a0=a0, duration_s=minutes * 60, seed=1, transients=3)]


@st.cache_data(show_spinner="Processing…")
def processed(_rec, key, calib, do_detrend, band, despike):
    return process(_rec.data, _rec.fs, calib, do_detrend, band, despike=despike)


@st.cache_data(show_spinner="Azimuthal H/V: rotating the horizontals in every window…")
def azimuthal_cached(_datas, fss, _cfg, step, key):
    az, curves = None, []
    for d, fs in zip(_datas, fss):
        az, c, _ = mhvsr_azimuthal(d, fs, _cfg, step)
        if len(c):
            curves.append(c)
    allc = np.concatenate(curves) if curves else np.empty((0, len(az), len(_cfg.grid)))
    return az, azimuthal_stats(az, allc, _cfg)


@st.cache_data(show_spinner="Diffuse-field H/V: averaging the power spectra of all windows…")
def diffuse_cached(_datas, fss, _cfg, key):
    return diffuse_field_hv(list(zip(_datas, fss)), _cfg)


@st.cache_data(show_spinner="Picking P and S…")
def auto_picks(_data, fs, key):
    p = pick_ps(_data, fs)
    r2 = lambda v: round(float(v), 2) if v is not None and np.isfinite(v) else np.nan  # noqa: E731
    return dict(P=r2(p.p), S=r2(p.s), quality=p.quality, dist=r2(round(p.distance_km)) if np.isfinite(p.distance_km)
                else np.nan, note=p.note)


@st.cache_data(show_spinner="Response spectra of both horizontals (and GMRot)…")
def hspec_cached(_an, _ae, dt, periods_t, damping, with_rot, key):
    return horizontal_spectra(_an, _ae, dt, np.array(periods_t), damping, with_rot)


@st.cache_data(show_spinner="Response spectrum…")
def spec_cached(_a, dt, periods_t, damping, key):
    s_ = response_spectra(_a, dt, np.array(periods_t), damping)
    return {k: s_[k] for k in ("SD", "SV", "SA", "PSV", "PSA")}


@st.cache_data
def tdi_cached(_a, dt, thr, cav_thr, key):
    return time_domain_ims(_a, dt, thr, cav_thr)


@st.cache_data(show_spinner="Fourier spectra…")
def fourier_cached(_x, dt, key):
    return fourier(_x, dt)


@st.cache_data(show_spinner="Smoothing the spectra…")
def smooth_cached(_f, _a, method, param, n_points, key):
    return smooth_spectrum(_f, _a, method, param, n_points)


@st.cache_data(show_spinner="Rotating horizontals…")
def horiz_cached(_ns, _ew, key):
    return horizontal_measures(_ns, _ew)


@st.cache_data(show_spinner="Integrating…")
def motion_cached(_x, fs, recorded, f_hp, key):
    return motion(_x, fs, recorded, f_hp)


def sci(x: float, digits: int = 2) -> str:
    """Readable number: plain for 0.01-9999, else a x 10^n with superscript exponent."""
    if not np.isfinite(x) or x == 0:
        return f"{x:g}"
    if 0.01 <= abs(x) < 1e4:
        return f"{x:.{digits + 1}g}"
    m, e = f"{x:.{digits - 1}e}".split("e")
    sup = str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m}×10{sup}"


def pick_band(x, fs):
    return _band(x, fs, 1.0, 10.0)


def decimate_for_plot(x, fs, max_pts=4000):
    step = max(1, len(x) // max_pts)
    return np.arange(0, len(x), step) / fs, x[::step]


AT_OPTIONS = {"STA/LTA (SESAME 2004, as Geopsy)": "stalta", "1-s RMS burst check": "rms", "None": "none"}


def anti_trigger_inputs(prefix: str, with_filter: bool = True) -> dict:
    """Anti-trigger widgets; returns the HVSRConfig fields. prefix keeps the keys of different tabs apart."""
    choice = st.selectbox("Anti-trigger (window selection)", list(AT_OPTIONS), key=f"{prefix}_at",
                          help="STA/LTA: the short-term/long-term average of the absolute amplitude must stay "
                               "between the limits on E, N and Z; windows are placed in the clean stretches, so a "
                               "transient only moves the next window. It also catches drop-outs (ratio too low). "
                               "1-s RMS: fixed windows; a window is rejected when its loudest 1-s RMS exceeds the "
                               "factor × its median 1-s RMS (bursts only).")
    kind = AT_OPTIONS[choice]
    out = {"anti_trigger": kind}
    if kind == "stalta":
        c1, c2, c3, c4 = st.columns(4)
        out["sta_s"] = c1.number_input("STA (s)", 0.1, 10.0, 1.0, key=f"{prefix}_sta")
        out["lta_s"] = c2.number_input("LTA (s)", 5.0, 300.0, 30.0, key=f"{prefix}_lta",
                                       help="The first LTA seconds of a record cannot be used (no full LTA yet).")
        out["stalta_min"] = c3.number_input("Min STA/LTA", 0.0, 1.0, 0.2, key=f"{prefix}_smin")
        out["stalta_max"] = c4.number_input("Max STA/LTA", 1.0, 20.0, 2.5, key=f"{prefix}_smax")
        if with_filter and st.checkbox("Compute STA/LTA on a band-pass filtered copy", False, key=f"{prefix}_sfilt",
                                       help="The filter is used only to find transients; H/V is computed from the "
                                            "unfiltered signal."):
            c1, c2 = st.columns(2)
            out["stalta_band"] = (c1.number_input("Filter low (Hz)", 0.01, 50.0, 0.5, key=f"{prefix}_sblo"),
                                  c2.number_input("Filter high (Hz)", 0.1, 100.0, 20.0, key=f"{prefix}_sbhi"))
    elif kind == "rms":
        out["transient_max"] = st.number_input("Reject a window if its loudest 1-s RMS > × its median", 1.5, 20.0,
                                               3.0, key=f"{prefix}_trans")
    return out


def load_settings():
    """Callback of the settings uploader: copy the file's values into the widgets' session state."""
    up = st.session_state.get("cfg_file")
    if up is None:
        return
    try:
        n, lim, ver = apply_settings(st.session_state, up.getvalue())
        if lim is not None:
            st.session_state["_inv_limits_loaded"] = lim
            st.session_state["_cfg_n"] = st.session_state.get("_cfg_n", 0) + 1
        msg = f"Loaded {n} settings from {up.name}."
        if ver and ver != __version__:
            msg += f" Saved with v{ver}, this is v{__version__}: check the values."
        st.session_state["_cfg_msg"] = ("ok", msg)
    except Exception as e:  # noqa: BLE001
        st.session_state["_cfg_msg"] = ("err", f"Could not read the settings file: {e}")


with st.sidebar:
    st.title("Seismo Analytic")
    st.caption(f"v{__version__} · HVSR and site characterisation")
    source = st.radio("Data", ["Upload files", "Synthetic demo"], horizontal=True, key="source")
    records = []
    if source == "Upload files":
        files = st.file_uploader("MiniSEED, SAC, GCF, GSE2, K-NET, SEISAN and other ObsPy formats; SAF (SESAME "
                                 "ASCII); PEER .AT2 (3 files per record); TSPAIR; text (E N Z columns)",
                                 accept_multiple_files=True,
                                 help="Counts-based formats (MiniSEED, SAC, GCF, …) use the calibration factor below. "
                                      "PEER files are in g and converted to m/s²; SAF files with UNITS m/s, mm/s, "
                                      "m/s², cm/s² or g are converted to SI. These are not divided by the factor.")
        fs_text = st.number_input("Sample rate for text files without a time column (Hz)", value=100.0, min_value=0.1,
                                  key="fs_text")
        if files:
            payload = tuple((f.name, f.getvalue()) for f in files)
            try:
                records, read_notes = load_uploaded(payload, fs_text)
                for n_ in read_notes:
                    st.warning(n_)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read the files: {e}")
            if files and not records:
                st.warning("No complete 3-component record found. Upload E, N and Z of the same recording.")
            used = {str(s) for r in records for s in r.source}
            unused = [f.name for f in files if f.name not in used]
            if records and unused:
                st.warning(f"{len(unused)} file(s) not used (no matching E, N and Z with the same start time): "
                           + ", ".join(unused[:6]) + (" …" if len(unused) > 6 else ""))
            if records:
                st.success(f"{len(records)} record(s) from {len(files)} file(s)")
    else:
        st.info("Synthetic noise with a known resonance, plus 3 transients. For testing only.")
        f0d = st.number_input("True f0 (Hz)", 0.1, 20.0, 1.0, key="demo_f0")
        a0d = st.number_input("True A0", 1.0, 20.0, 4.0, key="demo_a0")
        mins = st.slider("Length (min)", 10, 60, 30, key="demo_min")
        records = load_demo(f0d, a0d, mins)

    st.divider()
    st.subheader("Processing")
    sens = st.number_input("Calibration factor (counts per m/s, or per m/s² for accelerometers)", value=1.0,
                           min_value=1e-12, format="%.6g", key="sens",
                           help="Type the value from your station sheet as it is, e.g. 3000000000 for a broadband "
                                "HH channel or 1020000 for an HN accelerometer. The app divides the counts by it. "
                                "1 = leave the data in counts.")
    calib = 1.0 / sens                       # units per count, used everywhere below
    n_phys = sum(bool(r.units) for r in records)
    if n_phys:
        st.caption(f"{n_phys} of {len(records)} record(s) already in physical units (PEER / SAF): the calibration "
                   "factor is not applied to them.")
    if sens == 1.0:
        st.caption("Data in counts (no calibration factor set)." if n_phys < len(records) else "")
    elif sens < 1.0:
        st.warning(f"{sens:.4g} is very small for a calibration factor. Station sheets list counts per unit "
                   "(e.g. 3000000000). Enter that number as it is, not 1 / value.")
    else:
        st.caption(f"Counts ÷ {sens:.6g} → m/s (velocimeter) or m/s² (accelerometer).")
    do_detrend = st.checkbox("Linear detrend", True, key="detrend")
    use_bp = st.checkbox("Zero-phase bandpass", False, key="use_bp",
                         help="Off by default: the same filter on all components cancels in H/V. "
                              "Turn on for waveform viewing.")
    pref0 = records[0].prefix if records else ""
    lo_d, hi_d = default_band(pref0)
    band = None
    if use_bp:
        c1, c2 = st.columns(2)
        band = (c1.number_input("Low (Hz)", value=lo_d, min_value=0.001, key="bp_lo"),
                c2.number_input("High (Hz)", value=hi_d, key="bp_hi"))
    despike = st.checkbox("Hampel despike", False, key="despike")
    with st.expander("Settings file"):
        st.caption("Save every processing, HVSR and inversion setting to a JSON file, and load it later or send it "
                   "with your results, so the analysis can be repeated exactly.")
        st.download_button("Save settings (JSON)",
                           settings_json(st.session_state, __version__, st.session_state.get("_inv_limits")),
                           file_name="seismoanalytic_settings.json", mime="application/json", key="cfg_save",
                           width="stretch")
        st.file_uploader("Load settings (JSON)", type=["json"], key="cfg_file", on_change=load_settings)
        if "_cfg_msg" in st.session_state:
            kind, msg = st.session_state["_cfg_msg"]
            (st.success if kind == "ok" else st.error)(msg)

if not records:
    st.title("Seismo Analytic")
    st.markdown("Upload the E, N and Z files of one or more recordings in the sidebar, or try the synthetic demo.")
    st.stop()

def calib_of(r):
    """Units per count for this record: files already in physical units are not scaled."""
    return 1.0 if r.units else calib


def coord_input(col, label, lo, hi, value, fmt, key):
    """Number input for a coordinate. A value pushed into session_state (from an uploaded CSV) wins; the default
    is only passed on first creation, which avoids Streamlit's 'default value and Session State' warning."""
    kw = {} if key in st.session_state else {"value": float(value) if np.isfinite(value) else 0.0}
    return col.number_input(label, min_value=lo, max_value=hi, format=fmt, key=key, **kw)


def is_cal(r) -> bool:
    return bool(r.units) or calib != 1.0


proc = [processed(r, (r.label, r.n, r.fs, tuple(r.source)), calib_of(r), do_detrend, band, despike)
        for r in records]
labels = [f"{i + 1}. {r.label or 'record'} ({r.duration / 60:.1f} min, {r.fs:g} Hz)" for i, r in enumerate(records)]

tab_data, tab_gm, tab_spec, tab_hv, tab_diff, tab_about = st.tabs(
    ["1 · Data", "2 · Ground motion", "3 · Fourier spectra", "4 · HVSR", "5 · Diffuse field & inversion",
     "About and methods"])

# ------------------------------------------------------------------ 1. data
with tab_data:
    st.subheader(f"{len(records)} record(s)")
    st.dataframe(pd.DataFrame([dict(station=r.station, instrument=r.prefix, start=r.starttime, fs_Hz=r.fs,
                                    duration_s=round(r.duration, 1), files=", ".join(map(str, r.source)))
                               for r in records]), width="stretch", hide_index=True)
    k = st.selectbox("Show record", range(len(records)), format_func=lambda i: labels[i], key="wf")
    view = st.radio("View", ["Three components", "Acceleration · velocity · displacement"], horizontal=True,
                    key="view")
    if view == "Three components":
        c1, c2, c3 = st.columns([1, 1, 1.4])
        show_fft = c1.checkbox("Show Fourier spectrum", True, key="d_fft")
        show_ko = c2.checkbox("Smooth the spectrum", True, key="d_ko", disabled=not show_fft)
        overlay = c3.checkbox("Also show the 3 components on one plot", False, key="d_ovl", disabled=not show_fft)
        c1, c2, c3 = st.columns([1.4, 1, 1])
        on_ = show_fft and show_ko
        sm_method = c1.selectbox("Smoothing method", list(SMOOTHERS), key="d_smm", disabled=not on_)
        p_lab, p_def, p_min, p_max, p_help = SMOOTHERS[sm_method]
        ko_bw = c2.number_input(p_lab, p_min, p_max, p_def, key=f"d_smp_{sm_method}", disabled=not on_, help=p_help)
        ko_np = int(c3.number_input("Output points", 50, 2000, 300, step=50, key="d_konp", disabled=not on_,
                                    help="Log-spaced frequencies the smoothed spectrum is evaluated at."))
        sm_lab = f"{sm_method}, {p_lab.split(' (')[0].lower()} {ko_bw:g}" + (" Hz" if "(Hz)" in p_lab else "")
        rk_, dt_ = records[k], 1.0 / records[k].fs
        dkey = (labels[k], calib, do_detrend, band, despike)
        if show_fft:
            fig = make_subplots(rows=3, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.08,
                                vertical_spacing=0.05, shared_xaxes="columns",
                                subplot_titles=("Waveform", "Fourier spectrum", "", "", "", ""))
        else:
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03)
        peak_rows = []
        for j, c in enumerate("NEZ"):
            t, y = decimate_for_plot(proc[k][c], rk_.fs)
            fig.add_trace(go.Scattergl(x=t, y=y, name=COMP_NAMES[c], line=dict(width=0.8, color=COLORS[c])),
                          row=j + 1, col=1)
            fig.update_yaxes(title_text=COMP_NAMES[c], row=j + 1, col=1)
            if not show_fft:
                continue
            f_, a_ = fourier_cached(proc[k][c], dt_, dkey + (c,))
            ft, at_ = thin_loglog(f_, a_)
            fig.add_trace(go.Scattergl(x=ft, y=at_, name="Original", line=dict(width=0.7, color="#222222"),
                                       showlegend=j == 0, legendgroup="orig"), row=j + 1, col=2)
            row = {"Component": COMP_NAMES[c], "Original peak": a_.max(), "at freq (Hz)": f_[int(np.argmax(a_))]}
            if show_ko:
                fs_, as_ = smooth_cached(f_, a_, sm_method, ko_bw, ko_np, dkey + (c,))
                fig.add_trace(go.Scatter(x=fs_, y=as_, name=f"Smoothed ({sm_lab})",
                                         line=dict(width=2.2, color="#d62728"), showlegend=j == 0,
                                         legendgroup="ko"), row=j + 1, col=2)
                row.update({"Smoothed peak": as_.max(), "at freq (Hz) ": fs_[int(np.argmax(as_))]})
            fig.update_xaxes(type="log", row=j + 1, col=2)
            fig.update_yaxes(type="log", exponentformat="power", row=j + 1, col=2)
            peak_rows.append(row)
        fig.update_xaxes(title_text="Time (s)", row=3, col=1)
        if show_fft:
            fig.update_xaxes(title_text="Frequency (Hz)", row=3, col=2)
            fig.update_layout(height=640, margin=dict(l=40, r=10, t=30, b=40),
                              legend=dict(x=0.99, xanchor="right", y=1.0, yanchor="bottom", orientation="h"))
        else:
            fig.update_layout(height=520, showlegend=False, margin=dict(l=40, r=10, t=10, b=40))
        chart(st, fig)
        if show_fft and overlay:
            fo = go.Figure()
            for c in "NEZ":
                f_, a_ = fourier_cached(proc[k][c], dt_, dkey + (c,))
                ft, at_ = thin_loglog(f_, a_)
                fo.add_trace(go.Scattergl(x=ft, y=at_, name=COMP_NAMES[c], opacity=0.55 if show_ko else 1.0,
                                          line=dict(width=0.8, color=COLORS[c]), legendgroup=c))
                if show_ko:
                    fs_, as_ = smooth_cached(f_, a_, sm_method, ko_bw, ko_np, dkey + (c,))
                    fo.add_trace(go.Scatter(x=fs_, y=as_, name=f"{COMP_NAMES[c]} smoothed", legendgroup=c,
                                            line=dict(width=2.6, color=COLORS[c])))
            fo.update_layout(title=dict(text="Fourier spectra (3-component)", font=dict(size=15)), height=520,
                             xaxis=dict(type="log", title="Frequency (Hz)"),
                             yaxis=dict(type="log", title="Fourier amplitude", exponentformat="power"),
                             margin=dict(l=50, r=10, t=40, b=40), legend=dict(x=0.01, y=0.01, yanchor="bottom"))
            chart(st, fo)
        if show_fft:
            pk_df = pd.DataFrame(peak_rows)
            show_pk = pk_df.copy()
            for col in pk_df.columns[1:]:
                show_pk[col] = [f"{v:.4f}" if "freq" in col else sci(v, 6) for v in pk_df[col]]
            st.dataframe(show_pk, hide_index=True, width="stretch")
            u_sig = units(recorded_quantity(rk_.prefix), calibrated=is_cal(rk_))[recorded_quantity(rk_.prefix)]
            st.caption(f"Fourier amplitude |FFT|·dt of the processed record as plotted (units: {u_sig}·s), "
                       "5 % cosine taper, DC removed. The spectrum is drawn with a min/max reduction per log-frequency "
                       "bin for speed; peaks in the table use every FFT bin."
                       + (f" Smoothing: {sm_lab}, evaluated at {ko_np} log-spaced frequencies, window normalised over "
                          "all FFT bins." if show_ko else ""))
            st.download_button("Download peak table (CSV)",
                               f"# {rk_.label}; calibration factor {sens:g} counts per unit"
                               + (f"; smoothing {sm_lab}, {ko_np} points" if show_ko else "") + "\n"
                               + pk_df.to_csv(index=False), file_name=f"fourier_peaks_{rk_.station}.csv")
    else:
        rk = records[k]
        c1, c2, c3 = st.columns(3)
        comp = c1.selectbox("Component", list("NEZ"), format_func=COMP_NAMES.get, key="mcomp")
        rq = c2.selectbox("Sensor records", QUANTITIES, index=QUANTITIES.index(recorded_quantity(rk.prefix)),
                          key=f"rq{k}", help="Guessed from the channel code: HN/EN = accelerometer (acceleration), "
                                             "HH/BH/EH/SH = seismometer (velocity). Change it if the guess is wrong.")
        f_hp = c3.number_input("Baseline high-pass (Hz)", 0.0, 10.0, float(band[0]) if band else float(lo_d),
                               key="fhp", help="Applied after each integration to remove the drift that "
                                               "integration builds up from offsets and long-period noise. 0 = detrend only.")
        mo = motion_cached(proc[k][comp], rk.fs, rq, f_hp, (labels[k], comp, calib, do_detrend, band, despike))
        un = units(rq, calibrated=is_cal(rk))
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04)
        for j, q in enumerate(QUANTITIES):
            t, y = decimate_for_plot(mo[q], rk.fs)
            fig.add_trace(go.Scattergl(x=t, y=y, name=q, line=dict(width=0.8, color=MOTION_COLORS[q])),
                          row=j + 1, col=1)
            fig.update_yaxes(title_text=f"{q.capitalize()} ({un[q]})", row=j + 1, col=1)
        fig.update_xaxes(title_text="Time (s)", row=3, col=1)
        fig.update_layout(height=620, showlegend=False, margin=dict(l=60, r=10, t=30, b=40),
                          title=dict(text=f"{COMP_NAMES[comp]} · {rk.label}", font=dict(size=14)))
        chart(st, fig)
        pk = {q: float(np.max(np.abs(mo[q]))) for q in QUANTITIES}
        m = st.columns(3)
        m[0].metric(f"PGA ({un['acceleration']})", f"{pk['acceleration']:.4g}")
        m[1].metric(f"PGV ({un['velocity']})", f"{pk['velocity']:.4g}")
        m[2].metric(f"PGD ({un['displacement']})", f"{pk['displacement']:.4g}")
        if is_cal(rk):
            G = 9.80665
            st.markdown(f"**PGA ≈ {sci(pk['acceleration'] * 100)} cm/s² (gal) ≈ {sci(pk['acceleration'] / G)} g**")
        # ---- table: every component + horizontal combinations
        mkey = (labels[k], rq, f_hp, calib, do_detrend, band, despike)
        mall = {c: motion_cached(proc[k][c], rk.fs, rq, f_hp, (labels[k], c, calib, do_detrend, band, despike))
                for c in "NEZ"}
        hz = horiz_cached(mall["N"], mall["E"], mkey)
        peaks = {COMP_NAMES[c]: {q: float(np.max(np.abs(mall[c][q]))) for q in QUANTITIES} for c in "NEZ"}
        peaks.update({d: v for d, v in hz.items() if not d.startswith("_")})
        cal = is_cal(rk)
        rows, raw = [], []
        for name, v in peaks.items():
            r_ = {"Component / combination": name, f"PGA ({un['acceleration']})": sci(v["acceleration"], 4)}
            w_ = {"component": name, f"PGA_{un['acceleration']}": v["acceleration"]}
            if cal:
                r_["PGA (gal)"], r_["PGA (g)"] = sci(v["acceleration"] * 100, 4), sci(v["acceleration"] / 9.80665, 4)
                w_["PGA_gal"], w_["PGA_g"] = v["acceleration"] * 100, v["acceleration"] / 9.80665
            r_[f"PGV ({un['velocity']})"], w_[f"PGV_{un['velocity']}"] = sci(v["velocity"], 4), v["velocity"]
            if cal:
                r_["PGV (cm/s)"], w_["PGV_cm/s"] = sci(v["velocity"] * 100, 4), v["velocity"] * 100
            r_[f"PGD ({un['displacement']})"], w_[f"PGD_{un['displacement']}"] = sci(v["displacement"], 4), v["displacement"]
            rows.append(r_)
            raw.append(w_)
        st.markdown("**Peak values: components and horizontal combinations**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        band_txt = f"{band[0]:g}–{band[1]:g} Hz bandpass" if band else "no bandpass"
        st.caption(f"Horizontal combinations use North-South and East-West; Z (Vertical) is reported separately. "
                   f"GMRotD50 and GMRotI50 (Boore et al. 2006): rotation 0–89° in 1° steps; GMRotI50 angle "
                   f"{hz['_angle_deg']:g}°, chosen across PGA, PGV and PGD (Boore et al. use response-spectral "
                   f"periods). Processing: {band_txt}, {f_hp:g} Hz baseline high-pass.")
        meta = (f"# {rk.label}; sensor records {rq}; calibration factor {sens:g} counts per unit; {band_txt}; "
                f"baseline high-pass {f_hp:g} Hz; GMRotI50 angle {hz['_angle_deg']:g} deg\n")
        st.download_button("Download table (CSV)", meta + pd.DataFrame(raw).to_csv(index=False),
                           file_name=f"peaks_{rk.station}_{rk.prefix}_{str(rk.starttime).replace(':', '')}.csv")
        st.caption(f"Recorded quantity: {rq}. The others are derived (integration with a {f_hp:g} Hz high-pass "
                   "after each step, or differentiation)."
                   + ("" if is_cal(rk) else " Set the calibration in the sidebar to get physical units."))

# ------------------------------------------------------------------ 2. ground motion
with tab_gm:
    st.subheader("Ground-motion intensity measures")
    c1, c2, c3 = st.columns([2, 1, 1])
    kg = c1.selectbox("Record", range(len(records)), format_func=lambda i: labels[i], key="gm_rec")
    rg = records[kg]
    rqg = c2.selectbox("Sensor records", QUANTITIES, index=QUANTITIES.index(recorded_quantity(rg.prefix)),
                       key=f"gm_rq{kg}", help="Same guess as in 1 · Data (HH/BH/EH = velocity, HN = acceleration).")
    f_hpg = c3.number_input("Baseline high-pass (Hz)", 0.0, 10.0, float(band[0]) if band else float(lo_d),
                            key="gm_fhp", help="Applied after each integration / to the acceleration used here.")
    with st.expander("Settings: response spectra, durations, spectrum intensities", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        damp = c1.number_input("Damping (%)", 0.5, 30.0, 5.0, key="gm_damp") / 100.0
        t_min = c2.number_input("Shortest period (s)", 0.005, 1.0, 0.01, format="%.3f", key="gm_tmin")
        t_max = c3.number_input("Longest period (s)", 1.0, 20.0, 10.0, key="gm_tmax")
        n_per = int(c4.number_input("Number of periods", 20, 300, 100, key="gm_nper"))
        c1, c2, c3, c4 = st.columns(4)
        thr_g = c1.number_input("Bracketed-duration threshold (g)", 0.0001, 1.0, 0.05, format="%.4f", key="gm_thr")
        cav_thr = c2.number_input("CAV5 threshold (cm/s²)", 0.1, 100.0, 5.0, key="gm_cavthr")
        si_rng = c3.slider("Housner SI period range (s)", 0.05, 5.0, (0.1, 2.5), key="gm_si")
        asi_rng = c4.slider("ASI period range (s)", 0.02, 2.0, (0.1, 0.5), key="gm_asi")
        do_rot = st.checkbox("Compute GMRotD50 and GMRotI50 spectra (about 10–15 s on a 15-min, 200-Hz record; "
                             "cached afterwards)", True, key="gm_rot")
    cal_g = is_cal(rg)
    if not cal_g:
        st.warning("No calibration set: values are in counts. Thresholds in g and cm/s², Arias intensity and the "
                   "g / gal conversions only make sense after calibration (sidebar).")
    fsg, dtg = rg.fs, 1.0 / rg.fs
    gkey = (labels[kg], calib, do_detrend, band, despike, rqg, f_hpg)
    mot = {c: motion_cached(proc[kg][c], fsg, rqg, f_hpg, (labels[kg], c, calib, do_detrend, band, despike))
           for c in "NEZ"}
    acc = {c: mot[c]["acceleration"] for c in "NEZ"}
    periods = default_periods(t_min, t_max, n_per)
    hs = hspec_cached(acc["N"], acc["E"], dtg, tuple(periods), damp, do_rot, gkey)
    spec = {"North-South": hs["North-South"], "East-West": hs["East-West"],
            "Z (Vertical)": spec_cached(acc["Z"], dtg, tuple(periods), damp, gkey + ("Z",)),
            "Geometric mean": hs["Geometric mean"], "Envelope": hs["Envelope"]}
    if do_rot:
        spec["GMRotD50"], spec["GMRotI50"] = hs["GMRotD50"], hs["GMRotI50"]
    ung = units(rqg, calibrated=cal_g)
    ua, uv, ud = ung["acceleration"], ung["velocity"], ung["displacement"]
    CURVE_COL = {"North-South": COLORS["N"], "East-West": COLORS["E"], "Z (Vertical)": COLORS["Z"],
                 "Geometric mean": "#111111", "Envelope": "#8c564b", "GMRotD50": "#1f4fd1", "GMRotI50": "#d62728"}

    # ---- A. response spectra
    st.markdown("#### Response spectra (Nigam & Jennings 1969)")
    c1, c2 = st.columns([3, 1])
    show = c1.multiselect("Curves", list(spec), default=["North-South", "East-West", "Geometric mean"], key="gm_curves")
    true_too = c2.checkbox("Also true SA and SV (dashed)", False, key="gm_true")
    ylog = c2.checkbox("Log y axis", False, key="gm_ylog")
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=(f"Acceleration ({ua})", f"Velocity ({uv})", f"Displacement ({ud})"))
    for name in show:
        s_, col = spec[name], CURVE_COL[name]
        if name.startswith("GMRot"):
            fig.add_trace(go.Scatter(x=periods, y=s_["SA"], name=f"{name} (SA)", legendgroup=name,
                                     line=dict(color=col, width=2.2, dash="dash" if name.endswith("I50") else "solid")),
                          row=1, col=1)
            continue
        for j, q in enumerate(("PSA", "PSV", "SD")):
            fig.add_trace(go.Scatter(x=periods, y=s_[q], name=name, legendgroup=name, showlegend=j == 0,
                                     line=dict(color=col, width=1.8)), row=1, col=j + 1)
        if true_too:
            for j, q in enumerate(("SA", "SV")):
                fig.add_trace(go.Scatter(x=periods, y=s_[q], name=f"{name} {q}", legendgroup=name, showlegend=False,
                                         line=dict(color=col, width=1.1, dash="dash")), row=1, col=j + 1)
    for j in (1, 2, 3):
        fig.update_xaxes(type="log", title_text="Period (s)", row=1, col=j)
        if ylog:
            fig.update_yaxes(type="log", row=1, col=j)
    fig.update_layout(height=430, margin=dict(l=40, r=10, t=40, b=40), legend=dict(orientation="h", y=-0.25))
    chart(st, fig)
    st.caption(f"{damp * 100:g} % damping, {n_per} periods from {t_min:g} to {t_max:g} s. Solid = pseudo spectra "
               "(PSA = ω²·SD, PSV = ω·SD); dashed = true peaks SA, SV. Geometric mean = √(NS·EW) at each period, "
               "as recorded; envelope = max(NS, EW). GMRot curves are SA and appear in the acceleration panel only.")

    # ---- B. GMRotD50 / GMRotI50
    if do_rot:
        st.markdown("#### Rotation-dependent and -independent spectra: GMRotD50 and GMRotI50 (Boore et al. 2006)")
        ang = hs["_angle_deg"]
        c1, c2 = st.columns([3, 2])
        fig = go.Figure([
            go.Scatter(x=periods, y=hs["GMRotD50"]["SA"], name="GMRotD50", line=dict(color="#1f4fd1", width=2.5)),
            go.Scatter(x=periods, y=hs["GMRotI50"]["SA"], name="GMRotI50",
                       line=dict(color="#d62728", width=2.5, dash="dash")),
            go.Scatter(x=periods, y=hs["Geometric mean"]["SA"], name="Geometric mean (as recorded)",
                       line=dict(color="gray", width=1.2, dash="dot"))])
        fig.update_layout(xaxis=dict(type="log", title="Period (s)"), yaxis=dict(title=f"SA ({ua})"), height=420,
                          margin=dict(l=40, r=10, t=10, b=40), legend=dict(x=0.99, xanchor="right", y=0.99))
        chart(c1, fig)
        key_T = [t for t in (0.01, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0) if t_min <= t <= t_max]
        li = lambda y: np.interp(np.log(key_T), np.log(periods), y)  # noqa: E731
        kt = {"Geometric mean": li(hs["Geometric mean"]["SA"]), "GMRotD50": li(hs["GMRotD50"]["SA"]),
              "GMRotI50": li(hs["GMRotI50"]["SA"])}
        c2.markdown(f"**GMRotI50 angle: {ang:.0f}°**")
        c2.dataframe(pd.DataFrame({"T (s)": [f"{t:g}" for t in key_T],
                                   **{f"{k} SA": [sci(v, 4) for v in vals] for k, vals in kt.items()},
                                   "D50 / I50": [f"{a / b:.3f}" if b > 0 else "–"
                                                 for a, b in zip(kt["GMRotD50"], kt["GMRotI50"])]}),
                     hide_index=True, width="stretch")
        c2.caption("SA at key periods (log interpolation; T = 0.01 s ≈ PGA). Rotation 0–179° in 1° steps. "
                   "GMRotD50 = median over angles at each period; GMRotI50 = one angle for all periods, the one "
                   "minimising Σ(GM(θ,T)/GMRotD50(T) − 1)².")

    # ---- C. durations and energy
    st.markdown("#### Durations and energy: Arias build-up (Husid plot)")
    thr_ms2, cav_ms2 = thr_g * G_ACC, cav_thr / 100.0
    tdi = {c: tdi_cached(acc[c], dtg, thr_ms2, cav_ms2, gkey + (c,)) for c in "NEZ"}
    cd = st.radio("Component on the top panel", list("NEZ"), format_func=COMP_NAMES.get, horizontal=True, key="gm_dc")
    d_ = tdi[cd]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.55, 0.45])
    t, y = decimate_for_plot(acc[cd], fsg, 6000)
    fig.add_trace(go.Scattergl(x=t, y=y, name=f"{COMP_NAMES[cd]} acceleration", showlegend=False,
                               line=dict(width=0.7, color=COLORS[cd])), row=1, col=1)
    if np.nanmax(np.abs(acc[cd])) >= 0.5 * thr_ms2:   # draw threshold only if the signal comes near it
        for sgn in (1, -1):
            fig.add_hline(y=sgn * thr_ms2, line=dict(color="orange", dash="dash", width=1), row=1, col=1)
    else:   # otherwise the ±threshold lines would squash the trace to a flat line
        fig.add_annotation(text=f"±{thr_g:g} g threshold ({thr_ms2:.3g} {ua}) not reached: lines hidden",
                           xref="x domain", yref="y domain", x=0.01, y=0.98, showarrow=False,
                           font=dict(size=11, color="orange"), row=1, col=1)
    if np.isfinite(d_["_tb0"]):
        fig.add_vrect(x0=d_["_tb0"], x1=d_["_tb1"], fillcolor="orange", opacity=0.12, line_width=0, row=1, col=1,
                      annotation_text="bracketed", annotation_position="top left")
    if np.isfinite(d_["_t5"]):
        fig.add_vrect(x0=d_["_t5"], x1=d_["_t95"], fillcolor="green", opacity=0.10, line_width=0, row=2, col=1,
                      annotation_text=f"D5–95 {COMP_NAMES[cd]}", annotation_position="top left")
    for c in "NEZ":
        ia = arias_buildup(acc[c], dtg)
        t, y = decimate_for_plot(ia / ia[-1] if ia[-1] > 0 else ia, fsg, 6000)
        fig.add_trace(go.Scattergl(x=t, y=y, name=COMP_NAMES[c], line=dict(width=1.6, color=COLORS[c])), row=2, col=1)
    for lv in (0.05, 0.75, 0.95):
        fig.add_hline(y=lv, line=dict(color="gray", dash="dot", width=1), row=2, col=1)
    fig.update_yaxes(title_text=f"Acceleration ({ua})", row=1, col=1)
    fig.update_yaxes(title_text="Normalised Arias", range=[0, 1.03], row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_layout(height=540, margin=dict(l=50, r=10, t=10, b=40), legend=dict(orientation="h", y=-0.15))
    chart(st, fig)
    st.caption(f"Orange dashed = ±{thr_g:g} g bracketed-duration threshold; dotted lines = 5, 75 and 95 % of the "
               "Arias intensity (significant durations D5–75 and D5–95).")

    # ---- D. summary table
    st.markdown("#### All intensity measures")
    hz_g = horiz_cached(mot["N"], mot["E"], (labels[kg], rqg, f_hpg, calib, do_detrend, band, despike))
    COLS = ["North-South", "East-West", "Z (Vertical)", "Geometric mean (H)", "GMRotD50", "GMRotI50"]
    cc = {"North-South": "N", "East-West": "E", "Z (Vertical)": "Z"}
    u_ = lambda s_: s_ if cal_g else "counts-based"  # noqa: E731
    table = []

    def add(name, unit, vals):
        table.append({"Intensity measure": name, "Unit": unit, **{k: vals.get(k, np.nan) for k in COLS}})

    for q, lab, un_ in (("acceleration", "PGA", ua), ("velocity", "PGV", uv), ("displacement", "PGD", ud)):
        v = {k: float(np.max(np.abs(mot[c][q]))) for k, c in cc.items()}
        v.update({"Geometric mean (H)": hz_g["Geometric mean (as recorded)"][q],
                  "GMRotD50": hz_g["GMRotD50"][q], "GMRotI50": hz_g["GMRotI50"][q]})
        add(lab, un_, v)
        if q == "acceleration" and cal_g:
            add("PGA", "g", {k: x / G_ACC for k, x in v.items()})
    for nm, un_ in (("Bracketed duration", "s"), ("Uniform duration", "s"), ("Significant duration D5-95", "s"),
                    ("Significant duration D5-75", "s"), ("Arias intensity", u_("m/s")), ("CAV", u_("m/s")),
                    ("CAV5", u_("m/s")), ("Arms (whole record)", ua), ("Arms (D5-95 window)", ua)):
        v = {k: tdi[c][nm] for k, c in cc.items()}
        v["Geometric mean (H)"] = float(np.sqrt(v["North-South"] * v["East-West"]))
        add(nm, un_, v)
    for nm, un_, q, rng_, fn in ((f"Housner SI ({si_rng[0]:g}–{si_rng[1]:g} s)", u_("m"), "PSV", si_rng, housner_si),
                                 (f"ASI ({asi_rng[0]:g}–{asi_rng[1]:g} s)", u_("m/s"), "PSA", asi_rng, asi)):
        v = {k: fn(periods, spec[k][q], *rng_) for k in cc}
        v["Geometric mean (H)"] = fn(periods, spec["Geometric mean"][q], *rng_)
        add(nm, un_, v)
    tab_df = pd.DataFrame(table)
    show_df = tab_df.copy()
    for k in COLS:
        show_df[k] = [("–" if not np.isfinite(x) else sci(x, 4)) for x in tab_df[k]]
    st.dataframe(show_df, hide_index=True, width="stretch")
    band_g = f"{band[0]:g}-{band[1]:g} Hz bandpass" if band else "no bandpass"
    st.caption("Horizontal combinations use North-South and East-West. For PGA/PGV/PGD, GMRotD50/I50 rotate the time "
               "series (0–89°); for durations and energy the horizontal value is √(NS·EW); SI and ASI integrate the "
               "geometric-mean spectrum. Bracketed and uniform durations are 0 when the threshold is never reached.")
    meta = (f"# {rg.label}; sensor records {rqg}; calibration factor {sens:g} counts per unit; {band_g}; baseline high-pass "
            f"{f_hpg:g} Hz; damping {damp * 100:g} %; bracketed threshold {thr_g:g} g; CAV5 threshold {cav_thr:g} cm/s2"
            + (f"; GMRotI50 angle (spectra) {hs['_angle_deg']:g} deg" if do_rot else "") + "\n")
    sp_df = pd.DataFrame({"period_s": periods})
    for name, s_ in spec.items():
        for q, v in s_.items():
            sp_df[f"{name}_{q}"] = v
    c1, c2 = st.columns(2)
    stem = f"{rg.station}_{rg.prefix}_{str(rg.starttime).replace(':', '')}"
    c1.download_button("Download intensity measures (CSV)", meta + tab_df.to_csv(index=False),
                       file_name=f"IMs_{stem}.csv")
    c2.download_button("Download response spectra (CSV)", meta + sp_df.to_csv(index=False),
                       file_name=f"spectra_{stem}.csv")

# ------------------------------------------------------------------ 2. spectra
with tab_spec:
    k2 = st.selectbox("Record", range(len(records)), format_func=lambda i: labels[i], key="sp")
    r = records[k2]
    c1, c2 = st.columns([3, 1])
    t0, t1 = c1.slider("Time window (s)", 0.0, float(r.duration), (0.0, float(r.duration)))
    b = c2.number_input("Konno–Ohmachi b", 5.0, 100.0, 20.0, key="fs_b")
    c1, c2, c3 = st.columns([2, 1, 1])
    tap_kind = c1.selectbox("Taper", TAPERS, key="fs_taper",
                            help="Cosine (Tukey): flat middle, tapered ends. Hann, Hamming and Linear (Bartlett) taper "
                                 "the whole window. None = boxcar (no taper).")
    tap_frac = c2.number_input("Tapered fraction (%)", 0.0, 100.0, 5.0, step=1.0, key="fs_tapfrac",
                               disabled=not tap_kind.startswith("Cosine"),
                               help="Cosine taper only: share of the window tapered in total, half at each end. "
                                    "100 % = Hann.") / 100.0
    e_corr = c3.checkbox("Correct for window energy", True, key="fs_ecorr",
                         help="Divide by the RMS of the taper so that different tapers give comparable amplitudes.")
    i0, i1 = int(t0 * r.fs), int(t1 * r.fs)
    if i1 - i0 < 10 * r.fs:
        st.warning("Choose a window of at least 10 s.")
    else:
        grid = log_grid(max(0.02, 3 / (t1 - t0)), 0.45 * r.fs, 300)
        spec = smoothed_spectra({c: proc[k2][c][i0:i1] for c in "ENZ"}, 1 / r.fs, grid, b, tap_frac, tap_kind, e_corr)
        fig = go.Figure([go.Scatter(x=grid, y=spec[c], name=COMP_NAMES[c], line=dict(color=COLORS[c])) for c in "NEZ"])
        fig.update_layout(xaxis=dict(type="log", title="Frequency (Hz)"), yaxis=dict(type="log", title="Amplitude"),
                          height=480, margin=dict(l=40, r=10, t=10, b=40))
        chart(st, fig)
        tdesc = f"cosine (Tukey) taper, {tap_frac * 100:g} % of the window" if tap_kind.startswith("Cosine") else \
            ("no taper" if tap_kind.startswith("None") else f"{tap_kind} window")
        st.caption(f"Smoothed Fourier amplitude (Konno–Ohmachi b = {b:g}), normalised by √(window length); {tdesc}"
                   + ("; divided by the taper RMS." if e_corr else "."))
        with st.expander("Show the taper"):
            nn = i1 - i0
            tt = np.arange(nn) / r.fs + t0
            step_ = max(1, nn // 2000)
            ftap = go.Figure(go.Scatter(x=tt[::step_], y=taper_window(nn, tap_kind, tap_frac)[::step_],
                                        line=dict(color="#444", width=2)))
            ftap.update_layout(height=220, margin=dict(l=40, r=10, t=10, b=40), xaxis_title="Time (s)",
                               yaxis=dict(title="Weight", range=[0, 1.05]))
            chart(st, ftap)

# ------------------------------------------------------------------ 3. HVSR
with tab_hv:
    mode = st.radio("Method", ["Ambient noise (MHVSR)", "Earthquake (EHVSR)"], horizontal=True, key="mode")
    with st.expander("Settings", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        hcomb = c1.selectbox("Horizontal combination", list(H_COMBINE), format_func=H_COMBINE.get, key="hcomb",
                             help="Definitions after Albarello & Lunedei (2013). RotDpp and single azimuth rotate the "
                                  "two horizontal time series before the FFT. Azimuth is clockwise from north: "
                                  "0° = N-S, 90° = E-W.")
        ko_b = c2.number_input("Konno–Ohmachi b", 5.0, 100.0, 20.0, key="hb")
        fmin = c3.number_input("f min (Hz)", 0.01, 5.0, 0.05, key="h_fmin")
        fmax = c4.number_input("f max (Hz)", 1.0, 100.0, 25.0, key="h_fmax")
        c1, c2, c3, c4 = st.columns(4)
        h_az = c1.number_input("Azimuth (°, clockwise from N)", 0.0, 179.0, 0.0, step=5.0, key="h_az",
                               disabled=hcomb != "azimuth", help="Single azimuth only.")
        rot_step = c2.number_input("Azimuthal interval (°)", 1.0, 45.0, 5.0, step=1.0, key="rot_step",
                                   disabled=hcomb != "rotdpp", help="RotDpp only: azimuths 0, step, … < 180°.")
        rot_pp = c3.number_input("ppth percentile (%)", 0.0, 100.0, 50.0, step=5.0, key="rot_pp",
                                 disabled=hcomb != "rotdpp",
                                 help="RotDpp only: 50 = RotD50 (median over directions), 100 = RotD100 (maximum).")
        c1, c2, c3, c4 = st.columns(4)
        f0_dist = c1.selectbox("Distribution of resonance (f0)", ["lognormal", "normal"], key="f0_dist",
                               help="Used for the f0 ± 1σ band of the individual curves' f0.")
        curve_dist = c2.selectbox("Distribution of mean curve", ["lognormal", "normal"], key="curve_dist",
                                  help="Lognormal: geometric mean ×/÷ e^σ (SESAME practice, never below zero). "
                                       "Normal: arithmetic mean ± σ.")
        h_first = c3.checkbox("Combine E, N before smoothing (hvsrpy, Geopsy order)", False, key="h_first",
                              disabled=hcomb in ("rotdpp", "azimuth"),
                              help="Default: smooth E and N, then combine. On: combine the raw amplitude "
                                   "spectra, then smooth (as hvsrpy and Geopsy 3). For random noise the combine-first order reads "
                                   "about 7 % lower; see validation/README.md.")
        h_pad = st.checkbox("Zero-pad the FFT of each window to a power of two ≥ 2¹⁵ (as hvsrpy)", False, key="h_pad",
                            help="Padding interpolates the spectrum; it adds no information. It changes single-window "
                                 "curves by ~1–2 % (mean curves < 0.3 %). Turn on with the hvsrpy order above to "
                                 "reproduce hvsrpy (validation/README.md).")
        c1, c2, c3, c4 = st.columns(4)
        pfmin = c1.number_input("Peak search from (Hz)", 0.01, 10.0, 0.1, key="h_pfmin")
        pfmax = c2.number_input("Peak search to (Hz)", 0.5, 100.0, 20.0, key="h_pfmax")
        amin = c3.number_input("Clear-peak min H/V", 1.0, 10.0, 2.0, key="h_amin")
        mincur = c4.number_input("Min curves per frequency", 1, 20, 3, key="h_mincur")
        if mode.startswith("Ambient"):
            c1, c2 = st.columns(2)
            win = c1.number_input("Window length (s)", 10.0, 600.0, 100.0, key="h_win")
            ovl = c2.slider("Overlap", 0.0, 0.9, 0.5, key="h_ovl")
            at_cfg = anti_trigger_inputs("h")
            show_pw = st.checkbox("Also show H/V from averaged spectral powers √(⟨H²⟩/⟨V²⟩) (Albarello & Lunedei "
                                  "2013)", True, key="show_pw",
                                  help="Ratio of the window-averaged horizontal and vertical powers instead of the "
                                       "average of per-window ratios; shown to be much less biased with tens of "
                                       "windows.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            s_len = c1.number_input("S window length (s)", 10.0, 300.0, 60.0, key="h_slen")
            snr = c2.number_input("Min spectral SNR", 1.0, 20.0, 5.0, key="h_snr")
            nied = bool(records) and all(any(NIED_FILE.search(str(s)) for s in (r.source or [])) for r in records)
            p_pad = c3.number_input("Pre-P noise ends before P (s)", 0.0, 30.0, 1.0 if nied else 5.0, key="h_ppad")
            n_min = c4.number_input("Min pre-P noise (s)", 2.0, 120.0, 5.0 if nied else 20.0, key="h_nmin",
                                    help="Triggered strong-motion records (K-NET, KiK-net) start only ~15 s before "
                                         "the trigger: use 5 s and 'Pre-P noise ends before P' 1 s. Frequencies "
                                         "below 3 / (noise length) are masked automatically.")
            if nied and (n_min > 5.0 or p_pad > 1.0):
                st.info("K-NET/KiK-net records start only ~15 s before the trigger: 'Min pre-P noise' 5 s and "
                        "'Pre-P noise ends before P' 1 s are recommended (otherwise most records are rejected).")
    cfg = HVSRConfig(h_combine=hcomb, azimuth_deg=h_az, rot_step_deg=rot_step, rot_percentile=rot_pp, ko_b=ko_b,
                     f_min=fmin, f_max=min(fmax, 0.45 * min(r.fs for r in records)),
                     peak_fmin=pfmin, peak_fmax=pfmax, peak_amin=amin, min_curves=int(mincur),
                     f0_dist=f0_dist, curve_dist=curve_dist,
                     combine_before_smoothing=h_first and hcomb not in ("rotdpp", "azimuth"), fft_pad=h_pad)
    h_txt = (f"azimuth {h_az:g}°" if hcomb == "azimuth" else
             f"RotD{rot_pp:g} ({rot_step:g}° steps)" if hcomb == "rotdpp" else hcomb) + (
             ", combined before smoothing" if cfg.combine_before_smoothing else "") + (
             ", zero-padded FFT" if cfg.fft_pad else "")
    show_pw = mode.startswith("Ambient") and st.session_state.get("show_pw", True)
    if mode.startswith("Ambient"):
        cfg.noise_win_s, cfg.noise_overlap = win, ovl
        for k, v in at_cfg.items():
            setattr(cfg, k, v)
    else:
        cfg.eq_windows, cfg.snr_min, cfg.p_pad_s = {"S": s_len, "S_coda": None}, snr, p_pad
        cfg.noise_min_s = n_min

    use_default = surface_default(records)
    use = st.multiselect("Records to use", range(len(records)), default=use_default,
                         format_func=lambda i: labels[i])
    if len(use_default) < len(records):
        st.caption("KiK-net surface and borehole records were uploaded: only the surface records are selected. A "
                   "borehole sensor sees a different H/V; mixed into one curve, its records act as outliers and "
                   "flatten the peak. Add them only to study the borehole curve on its own.")
    results = {}
    summary_rows = st.session_state.setdefault("summary_rows", {})
    if mode.startswith("Ambient"):
        curves, n_rej, power, per_sta = [], 0, {}, {}
        for i in use:
            c, nr = mhvsr_curves(proc[i], records[i].fs, cfg, power=power)
            curves += c
            per_sta.setdefault(records[i].station or "station", []).extend(c)
            n_rej += nr
        at_txt = {"stalta": f"STA/LTA {cfg.sta_s:g}/{cfg.lta_s:g} s within {cfg.stalta_min:g}–{cfg.stalta_max:g}"
                  + (f", filtered {cfg.stalta_band[0]:g}–{cfg.stalta_band[1]:g} Hz" if cfg.stalta_band else ""),
                  "rms": f"1-s RMS ≤ {cfg.transient_max:g} × median", "none": "no anti-trigger"}[cfg.anti_trigger]
        lost = (f"{n_rej} fixed-grid windows would have contained a transient" if cfg.anti_trigger == "stalta"
                else f"{n_rej} rejected")
        st.caption(f"{len(curves)} windows of {cfg.noise_win_s:g} s ({at_txt}); {lost}.")
        if cfg.anti_trigger != "none" and use:
            with st.expander("Anti-trigger: where the windows are"):
                j = st.selectbox("Record", use, format_func=lambda i: labels[i], key="at_rec")
                fs_j = records[j].fs
                starts_j, nw_j, _ = noise_window_starts(proc[j], fs_j, cfg)
                fig_at = go.Figure()
                if cfg.anti_trigger == "stalta":
                    n_j = len(proc[j]["Z"])
                    bad_j, rat_j = stalta_bad(proc[j], fs_j, 0, n_j, cfg)
                    R = np.vstack([rat_j[c] for c in rat_j])
                    blk = max(1, int(fs_j * 0.5))
                    m = R.shape[1] // blk * blk
                    with np.errstate(invalid="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        hi_ = np.nanmax(np.nanmax(R[:, :m], axis=0).reshape(-1, blk), axis=1)
                        lo_ = np.nanmin(np.nanmin(R[:, :m], axis=0).reshape(-1, blk), axis=1)
                    tt = (np.arange(len(hi_)) + 0.5) * blk / fs_j
                    fig_at.add_trace(go.Scatter(x=tt, y=hi_, name="highest STA/LTA of " + ", ".join(rat_j),
                                                line=dict(color="#c0392b", width=1)))
                    fig_at.add_trace(go.Scatter(x=tt, y=lo_, name="lowest", line=dict(color="#2c7fb8", width=1)))
                    for yv in (cfg.stalta_min, cfg.stalta_max):
                        fig_at.add_hline(y=yv, line=dict(color="black", dash="dash", width=1))
                    fig_at.update_yaxes(type="log", title="STA/LTA")
                    st.caption(f"{100 * bad_j.mean():.1f} % of the samples are outside the limits (incl. the first "
                               f"{cfg.lta_s:g} s without a full LTA). Shaded: the {len(starts_j)} windows used.")
                else:
                    z = np.asarray(proc[j]["Z"], float)
                    dec = max(1, len(z) // 20000)
                    fig_at.add_trace(go.Scatter(x=np.arange(0, len(z), dec) / fs_j, y=z[::dec], name="Z",
                                                line=dict(color="gray", width=1)))
                    st.caption(f"Shaded: the {len(starts_j)} windows that passed the 1-s RMS check.")
                for k, s0 in enumerate(starts_j):
                    fig_at.add_vrect(x0=s0 / fs_j, x1=(s0 + nw_j) / fs_j, fillcolor="#2ca25f",
                                     opacity=0.12 if k % 2 else 0.2, line_width=0)
                fig_at.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="time (s)",
                                     legend=dict(orientation="h", y=1.12))
                chart(st, fig_at)
        if curves:
            results["MHVSR"] = (site_stats(curves, cfg.noise_win_s, cfg), cfg.noise_win_s)
    else:
        st.markdown("**Arrival times** in seconds from the start of each record. Check them on the plot below "
                    "and type over any value to correct it.")
        src = st.radio("P and S from", ["Automatic (from the waveform)", "Theoretical (catalogue event + iasp91)"],
                       horizontal=True, key="pick_src")
        rows = []
        if src.startswith("Automatic"):
            for i in use:
                pk = auto_picks(proc[i], records[i].fs, (labels[i], records[i].n, calib, do_detrend, band, despike))
                rows.append({"record": labels[i], "P (s)": pk["P"], "S (s)": pk["S"], "quality": pk["quality"],
                             "S−P distance ≈ km": pk["dist"], "note": pk["note"]})
        else:
            st.caption("Finds catalogue events (USGS) whose P falls inside each record and computes the first P and "
                       "first S with the iasp91 model. Needs internet and the station coordinates.")
            stations = sorted({records[i].station for i in use})
            coord_file = st.file_uploader("Optional: station coordinates CSV (columns station, lat, lon)", type=["csv"],
                                          key="coords")
            known = {}
            if coord_file is not None:
                cdf = pd.read_csv(coord_file)
                cdf.columns = [c.lower().strip() for c in cdf.columns]
                known = {str(r.station): (float(r.lat), float(r.lon)) for r in cdf.itertuples()}
                if st.session_state.get("coords_sig") != (coord_file.name, coord_file.size):
                    st.session_state["coords_sig"] = (coord_file.name, coord_file.size)
                    for sta, (la, lo) in known.items():
                        st.session_state[f"lat{sta}"], st.session_state[f"lon{sta}"] = la, lo
            coords = {}
            for sta in stations:
                c1, c2 = st.columns(2)
                la, lo = known.get(sta, (np.nan, np.nan))
                coords[sta] = (coord_input(c1, f"{sta or 'station'} latitude", -90.0, 90.0, la, "%.4f", f"lat{sta}"),
                               coord_input(c2, f"{sta or 'station'} longitude", -180.0, 180.0, lo, "%.4f",
                                           f"lon{sta}"))
            c1, c2, c3 = st.columns(3)
            min_mag = c1.number_input("Min magnitude", 0.0, 9.0, 3.5)
            radius = c2.number_input("Max distance (degrees)", 0.5, 180.0, 20.0)
            theo = st.session_state.setdefault("theo", {})
            if c3.button("Find events", type="primary"):
                for i in use:
                    r_ = records[i]
                    if not r_.t0:
                        theo[labels[i]] = "no start time in this file"
                        continue
                    try:
                        evs = find_events(r_.t0, r_.duration, *coords[r_.station], min_mag, radius)
                        theo[labels[i]] = evs[0] if evs else "no catalogue event with P inside this record"
                    except Exception as e:  # noqa: BLE001
                        theo[labels[i]] = f"catalogue search failed: {type(e).__name__}"
            for i in use:
                ev = theo.get(labels[i])
                if isinstance(ev, dict):
                    rows.append({"record": labels[i], "P (s)": round(ev["P"], 2), "S (s)": round(ev["S"], 2),
                                 "event": f"M{ev['mag']:.1f} {ev['origin']} {ev['region']}",
                                 "distance km": round(ev["dist_km"], 1), "note": ""})
                else:
                    rows.append({"record": labels[i], "P (s)": np.nan, "S (s)": np.nan, "event": "",
                                 "distance km": np.nan, "note": ev or "press Find events"})
        tbl = pd.DataFrame(rows)
        tbl = st.data_editor(tbl, disabled=[c for c in tbl.columns if c not in ("P (s)", "S (s)")], hide_index=True,
                             width="stretch", key=f"picks_{src[:4]}")
        for col in ("P (s)", "S (s)"):
            tbl[col] = pd.to_numeric(tbl[col], errors="coerce")

        # ---- visual check of the picks and the windows they define
        if not use:
            st.info("Select at least one record above.")
            st.stop()
        kc = st.selectbox("Check picks on record", range(len(use)), format_func=lambda j: labels[use[j]], key="pkchk")
        i = use[kc]
        tp_, ts_ = tbl.iloc[kc]["P (s)"], tbl.iloc[kc]["S (s)"]
        fsr = records[i].fs
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04)
        for j, (c, lab) in enumerate((("Z", "Z (Vertical) 1–10 Hz"), ("E", "East-West 1–10 Hz"))):
            y = pick_band(proc[i][c], fsr)
            t, y = decimate_for_plot(y, fsr, 6000)
            fig.add_trace(go.Scattergl(x=t, y=y, line=dict(width=0.7, color=COLORS[c]), name=lab), row=j + 1, col=1)
            fig.update_yaxes(title_text=lab, row=j + 1, col=1)
        if np.isfinite(tp_):
            fig.add_vrect(x0=cfg.edge_s, x1=tp_ - cfg.p_pad_s, fillcolor="gray", opacity=0.12, line_width=0,
                          annotation_text="noise", annotation_position="top left")
            fig.add_vline(x=tp_, line=dict(color="black", width=2), annotation_text="P", annotation_position="bottom right")
        if np.isfinite(ts_):
            s_end = ts_ - cfg.s_pre_s + (cfg.eq_windows["S"] or 60.0)
            fig.add_vrect(x0=ts_ - cfg.s_pre_s, x1=s_end, fillcolor="orange", opacity=0.15, line_width=0,
                          annotation_text="S window", annotation_position="top left")
            fig.add_vline(x=ts_, line=dict(color="crimson", width=2), annotation_text="S", annotation_position="bottom right")
        fig.update_xaxes(title_text="Time (s)", row=2, col=1)
        fig.update_layout(height=380, showlegend=False, margin=dict(l=40, r=10, t=10, b=40))
        chart(st, fig)
        st.caption("Grey = pre-P noise used for the SNR test; orange = S window; S + coda runs from S to the end.")
        by_win, win_len, ev_rows, ev_ix = {}, {}, [], {}
        for i, row in zip(use, tbl.itertuples(index=False)):
            tp, ts = row[1], row[2]
            if not (np.isfinite(tp) and np.isfinite(ts)) or ts <= tp:
                for w in cfg.eq_windows:
                    ev_rows.append({"record": labels[i], "window": w, "status": "rejected",
                                    "reason": "no P/S time (fill in P and S above)"})
                continue
            c, info = ehvsr_curves(proc[i], records[i].fs, tp, ts, cfg)
            for w in cfg.eq_windows:
                if w in c:
                    ev_ix.setdefault(w, []).append(len(ev_rows))
                    ev_rows.append({"record": labels[i], "window": w, "status": "used", "reason": ""})
                    by_win.setdefault(w, []).append(c[w])
                    win_len.setdefault(w, []).append(info.get(f"{w}_win_s", np.nan))
                else:
                    ev_rows.append({"record": labels[i], "window": w, "status": "rejected",
                                    "reason": info.get("note") or info.get(f"{w}_note") or "no usable curve"})
        for w, cvs in by_win.items():
            cfg_w = replace(cfg, min_curves=min(cfg.min_curves, len(cvs)))
            if len(cvs) < cfg.min_curves:
                st.info(f"EHVSR {w}: {len(cvs)} record(s). The curve is shown, but the statistics and SESAME checks "
                        f"need several earthquakes (at least {cfg.min_curves}); upload more records of this station.")
            lw_w = float(np.nanmean(win_len[w]))            # actual window length (S + coda runs to the record end)
            res_w = site_stats(cvs, lw_w, cfg_w)
            results[f"EHVSR {w}"] = (res_w, lw_w)
            if res_w is not None and "keep" in res_w[1]:
                for k, r_ix in enumerate(ev_ix.get(w, [])):
                    if k < len(res_w[1]["keep"]) and not res_w[1]["keep"][k]:
                        ev_rows[r_ix].update(status="rejected",
                                             reason="f0 outside the station mean ± n·σ_ln (FDWRA, Cox et al. 2020)")
        if ev_rows:
            ev_df = pd.DataFrame(ev_rows)
            cnt = ev_df.groupby("window")["status"].value_counts().unstack(fill_value=0)
            st.markdown("**Per-event report** (every record, used or rejected, with the reason): " + "; ".join(
                f"{w}: {int(r.get('used', 0))} used, {int(r.get('rejected', 0))} rejected" for w, r in cnt.iterrows()))
            st.dataframe(ev_df.style.apply(lambda r: ["color: #c0392b" if r["status"] == "rejected" else ""] * len(r),
                                           axis=1), hide_index=True, width="stretch")
            st.download_button("Download per-event report (CSV)",
                               f"# EHVSR per-event report; seismoanalytic {__version__}\n" + ev_df.to_csv(index=False),
                               file_name="ehvsr_per_event_report.csv", key="ev_report_dl")
        if not by_win:
            reasons = [r["reason"] for r in ev_rows if r["status"] == "rejected"]
            n_noise = sum(r.startswith("pre-P noise") for r in reasons)
            n_nops = sum(r.startswith("no P/S") for r in reasons)
            if not ev_rows or n_nops == len(reasons):
                st.info("No usable record yet: fill in P and S for at least one record.")
            elif n_noise >= len(reasons) / 2:
                st.warning(f"No record passed the checks: {n_noise} of {len(reasons)} were rejected because the "
                           f"noise before P is shorter than 'Min pre-P noise' ({cfg.noise_min_s:g} s). Triggered "
                           "strong-motion records (K-NET, KiK-net) start only ~15 s before the trigger: in the "
                           "settings above set 'Min pre-P noise' to 5 s and 'Pre-P noise ends before P' to 1 s.")
            else:
                st.warning("No record passed the checks: see the reasons in the per-event report above.")

    ref_curves = []
    if results:
        with st.expander("Reference curves to overlay (Geopsy .hv or CSV)"):
            st.caption("Upload H/V curves from Geopsy (.hv), hvsrpy or another program (CSV / text: frequency and "
                       "H/V in the first two columns) to compare them with the curves computed here. For a fair "
                       "comparison use the same window length, smoothing, taper and horizontal combination; note "
                       "that Geopsy's cosine taper width of 5 % equals a 10 % Tukey taper here.")
            for up in st.file_uploader("Reference curve files", type=["hv", "csv", "txt", "dat"],
                                       accept_multiple_files=True, key="ref_hv") or []:
                try:
                    ref_curves.append(read_geopsy_hv(up.getvalue().decode("utf-8", errors="replace"), up.name))
                except ValueError as e:
                    st.warning(str(e))
    ref_colors = ["#1f77b4", "#ff7f0e", "#9467bd", "#17becf", "#e377c2"]
    for name, (res, lw) in results.items():
        st.divider()
        st.subheader(name)
        if res is None:
            st.warning("No frequency has enough valid curves. Lower 'Min curves per frequency' or add records.")
            continue
        s, d = res
        f = d["freqs"]
        fig = go.Figure()
        n_cv = len(d["curves"])
        step = max(1, n_cv // 200)                      # draw at most ~200 curves (all are used in the statistics)
        idx = np.arange(0, n_cv, step)
        kept_ix = [i for i in idx if d["keep"][i]]
        rej_ix = [i for i in idx if not d["keep"][i]]
        # 1. mean f0 ± 1σ of the individual curves (lognormal), shaded band behind everything
        f_c, f_lo, f_hi = s["f0_band_Hz"]
        if np.isfinite(f_lo):
            fig.add_vrect(x0=max(f_lo, cfg.f_min), x1=f_hi, fillcolor="rgba(230,80,80,0.15)", line_width=0,
                          layer="below")
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=(
                f"f0 of curves ±1σ ({s['f0_dist']}): {f_c:.3f} Hz ({f_lo:.3f}–{f_hi:.3f})"),
                marker=dict(symbol="square", size=12, color="rgba(230,80,80,0.35)")))
        # 2. individual curves: accepted light grey, rejected light red
        for j, i in enumerate(kept_ix):
            fig.add_trace(go.Scattergl(x=f, y=d["curves"][i], mode="lines", hoverinfo="skip", legendgroup="acc",
                                       name=f"accepted curves ({int(d['keep'].sum())})", showlegend=j == 0,
                                       line=dict(width=0.7, color="rgba(120,120,120,0.40)")))
        for j, i in enumerate(rej_ix):
            fig.add_trace(go.Scattergl(x=f, y=d["curves"][i], mode="lines", hoverinfo="skip", legendgroup="rej",
                                       name=f"rejected curves ({int((~d['keep']).sum())})", showlegend=j == 0,
                                       line=dict(width=0.7, color="rgba(220,60,60,0.35)", dash="dot")))
        # 3. mean ×/÷ e^σ as dashed lines
        sd_lab = "mean ×/÷ e^σ (±1σ)" if s["curve_dist"] == "lognormal" else "mean ± σ (±1σ)"
        if np.isfinite(d["hi"]).any():
            fig.add_trace(go.Scatter(x=f, y=d["hi"], name=sd_lab, legendgroup="sd",
                                     line=dict(color="black", width=1.6, dash="dash")))
            fig.add_trace(go.Scatter(x=f, y=d["lo"], showlegend=False, legendgroup="sd",
                                     line=dict(color="black", width=1.6, dash="dash")))
        # 4. mean curve, bold, on top of the curves
        fig.add_trace(go.Scatter(x=f, y=d["hv"], name=f"{s['curve_dist']} mean", line=dict(color="black", width=3.2)))
        for k_ref, rc in enumerate(ref_curves):
            col_r = ref_colors[k_ref % len(ref_colors)]
            fig.add_trace(go.Scatter(x=rc["freq"], y=rc["hv"], name=f"reference: {rc['name']}",
                                     line=dict(color=col_r, width=2.2, dash="dash")))
            if np.isfinite(rc["lo"]).any() and np.isfinite(rc["hi"]).any():
                for yy in (rc["lo"], rc["hi"]):
                    fig.add_trace(go.Scatter(x=rc["freq"], y=yy, showlegend=False, hoverinfo="skip",
                                             line=dict(color=col_r, width=0.8, dash="dot")))
        pw_curve = power_ratio_hv(power) if (name == "MHVSR" and show_pw) else None
        if pw_curve is not None:
            fig.add_trace(go.Scatter(x=f, y=pw_curve, name=f"√(⟨H²⟩/⟨V²⟩), {power['n']} windows (A&L 2013)",
                                     line=dict(color="#1f6fd1", width=2.0, dash="dashdot")))
        # 5. peaks of the individual accepted curves, and of the mean curve
        ok = d["keep"] & np.isfinite(d["curve_f0"])
        if ok.any():
            fig.add_trace(go.Scatter(x=d["curve_f0"][ok], y=d["curve_A0"][ok], mode="markers",
                                     name="peak of each accepted curve",
                                     marker=dict(symbol="circle-open", size=7, color="#7a1f1f", line=dict(width=1.3)),
                                     hovertemplate="%{x:.3f} Hz, H/V %{y:.2f}<extra></extra>"))
        if np.isfinite(s["f0_Hz"]):
            fig.add_trace(go.Scatter(x=[s["f0_Hz"]], y=[s["A0"]], mode="markers", name=(
                f"peak of mean: f0 {s['f0_Hz']:.3f} Hz, A0 {s['A0']:.2f}"),
                marker=dict(symbol="diamond", size=13, color="#7fd13b", line=dict(color="black", width=1.2))))
            fig.add_vline(x=s["f0_Hz"], line=dict(color="red", dash="dash", width=1.2))
        if np.isfinite(s["f_sec_Hz"]):
            fig.add_vline(x=s["f_sec_Hz"], line=dict(color="purple", dash="dot", width=1.2))
            fig.add_trace(go.Scatter(x=[s["f_sec_Hz"]], y=[s["A_sec"]], mode="markers",
                                     name=f"secondary peak {s['f_sec_Hz']:.3f} Hz",
                                     marker=dict(symbol="triangle-up", size=11, color="purple")))
        y_top = np.nanmax([np.nanmax(d["hv"]), np.nanmax(d["hi"]) if np.isfinite(d["hi"]).any() else 0,
                           np.nanmax(pw_curve) if pw_curve is not None and np.isfinite(pw_curve).any() else 0,
                           np.nanmax(d["curve_A0"][ok]) if ok.any() else 0])
        fig.update_layout(xaxis=dict(type="log", title="Frequency (Hz)", range=[np.log10(cfg.f_min), np.log10(cfg.f_max)]),
                          yaxis=dict(title="H/V amplitude", range=[0, 1.1 * y_top]),
                          height=520, margin=dict(l=50, r=10, t=10, b=40),
                          legend=dict(x=1.01, y=1.0, xanchor="left", font=dict(size=11)))
        chart(st, fig)
        if ref_curves:
            rows_r = []
            for rc in ref_curves:
                cmp_ = compare_curves(f, d["hv"], rc)
                if cmp_.get("n", 0) < 3:
                    rows_r.append({"reference": rc["name"], "note": "no common frequency band"})
                    continue
                rows_r.append({"reference": rc["name"], "common band (Hz)": f"{cmp_['band'][0]:.3g}–{cmp_['band'][1]:.3g}",
                               "f0 here (Hz)": round(cmp_["f0"], 4), "f0 reference (Hz)": round(cmp_["f0_ref"], 4),
                               "f0 diff %": round(cmp_["f0_diff_pct"], 2), "A0 diff %": round(cmp_["A0_diff_pct"], 2),
                               "curve: median |diff| %": round(cmp_["median_abs_diff_pct"], 2),
                               "curve: max |diff| %": round(cmp_["max_abs_diff_pct"], 2),
                               "f0 in file header": rc["meta"].get("f0_average"),
                               "windows in file": rc["meta"].get("n_windows")})
            st.dataframe(pd.DataFrame(rows_r), hide_index=True, width="stretch")
            st.caption("Differences of this curve relative to each reference, on the common frequency band (the "
                       "reference is interpolated onto this curve's frequencies in log-log space).")
        single_curve = int(d["keep"].sum()) < 2
        st.caption(f"Grey = accepted curves, red dotted = rejected (Cox et al. 2020), bold black = {s['curve_dist']} "
                   f"mean, dashed = {sd_lab}, circles = peak of each accepted curve, green diamond = peak of the "
                   f"mean (f0, A0), red band = {s['f0_dist']} mean ± 1σ of the curves' f0."
                   + (" Blue dash-dot = H/V from window-averaged powers √(⟨H²⟩/⟨V²⟩), Albarello & Lunedei (2013) "
                      "procedure 'a' (all windows passing the anti-trigger)." if pw_curve is not None else "")
                   + (f" {len(idx)} of {n_cv} curves are drawn; all are used in the statistics."
                      if step > 1 else "")
                   + (" With a single curve (one earthquake) there is no spread: upload several earthquakes of this "
                      "station to see the individual curves, ±1σ and the f0 band." if single_curve else ""))

        m = st.columns(5)
        m[0].metric("f0 (Hz)", f"{s['f0_Hz']:.3f}" if np.isfinite(s["f0_Hz"]) else "no clear peak")
        m[1].metric("T0 (s)", f"{s['T0_s']:.2f}" if np.isfinite(s["T0_s"]) else "–")
        m[2].metric("A0", f"{s['A0']:.2f}" if np.isfinite(s["A0"]) else f"max {s['A_max']:.2f}")
        single = s["n_kept"] < 2
        m[3].metric("SESAME reliable", "n/a" if single else s["sesame_reliable"])
        m[4].metric("SESAME clear peak", "n/a" if single else s["sesame_clear"])
        st.caption(f"Curves: {s['n_kept']} kept of {s['n_curves']}. "
                   + (f"Secondary peak {s['f_sec_Hz']:.3f} Hz. " if np.isfinite(s["f_sec_Hz"]) else "")
                   + (f"Lowest clear peak {s['f_low_Hz']:.3f} Hz." if np.isfinite(s["f_low_Hz"]) else ""))
        if s["n_f0_curves"] > 1:
            st.markdown(
                f"**f0 of the individual curves** ({s['n_f0_curves']} curves): "
                f"lognormal {s['f0_curves_lnmean_Hz']:.3f} Hz, σ_ln {s['f0_curves_sigma_ln']:.3f} "
                f"(T0 {s['T0_curves_lnmean_s']:.3f} s, same σ_ln) · "
                f"normal {s['f0_curves_mean_Hz']:.3f} ± {s['f0_curves_std_Hz']:.3f} Hz "
                f"(T0 {s['T0_curves_mean_s']:.3f} ± {s['T0_curves_std_s']:.3f} s)")

        c1, c2 = st.columns(2)
        c1.markdown("**Reliability (3 of 3 required)**")
        verdict = lambda t, p: "n/a (needs ≥ 2 curves)" if single and "σ" in t else ("PASS" if p else "FAIL")  # noqa: E731
        c1.dataframe(pd.DataFrame([dict(criterion=t, result=verdict(t, p)) for t, p in d["reliability"]]),
                     hide_index=True, width="stretch")
        c2.markdown("**Clear peak (5 of 6 required)**")
        c2.dataframe(pd.DataFrame([dict(criterion=t, result=verdict(t, p)) for t, p in d["clear"]]),
                     hide_index=True, width="stretch")

        if np.isfinite(s["f0_Hz"]):
            vs = st.number_input("Average Vs above the impedance contrast (m/s)", 50.0, 3000.0, 200.0, key=f"vs{name}")
            st.markdown(f"Single layer over half-space: depth ≈ **{depth_from_f0(s['f0_Hz'], vs):.0f} m** "
                        "(H = Vs / 4f0). Velocity and thickness trade off: this is not a unique answer.")

        out = pd.DataFrame({"freq_Hz": f, f"hv_{s['curve_dist']}_mean": d["hv"], "hv_minus_1sd": d["lo"],
                            "hv_plus_1sd": d["hi"],
                            ("sigma_ln" if s["curve_dist"] == "lognormal" else "sigma"): d["sigma_ln"],
                            "n_curves": d["n"]})
        if pw_curve is not None:
            out["hv_power_ratio_AL2013"] = pw_curve
        meta = dict(method=name, software=f"seismoanalytic {__version__}", summary=s,
                    settings={k_: v for k_, v in cfg.__dict__.items()},
                    records=[labels[i] for i in use])
        buf = io.StringIO()
        buf.write("# " + json.dumps(meta, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o)) + "\n")
        out.to_csv(buf, index=False)
        c1, c2 = st.columns(2)
        c1.download_button(f"Download {name} curve (CSV)", buf.getvalue(), file_name=f"{name.replace(' ', '_')}_curve.csv")
        c2.download_button(f"Download {name} in Geopsy .hv format", geopsy_hv_text(s, d, f"{name}, {h_txt}"),
                           file_name=f"{name.replace(' ', '_')}.hv",
                           help="Layout of Geopsy's .hv output: frequency, average, min and max (mean ÷/× e^σ), "
                                "with f0 and peak amplitude in the header.")

        nf = lambda v, k=3: round(float(v), k) if v is not None and np.isfinite(v) else None  # noqa: E731
        stations = sorted({f"{records[i].station} {records[i].prefix}".strip() for i in use})
        summary_rows[f"{name} | {', '.join(stations)} | {len(use)} rec | {h_txt}, b={cfg.ko_b:g}"] = {
            "method": name, "station": ", ".join(stations), "records": len(use),
            "curves kept / total": f"{s['n_kept']} / {s['n_curves']}", "window (s)": nf(lw, 1),
            "f0 (Hz)": nf(s["f0_Hz"]), "T0 (s)": nf(s["T0_s"], 2), "A0": nf(s["A0"], 2),
            "f0 per curve, lognormal mean (Hz)": nf(s["f0_curves_lnmean_Hz"]),
            "σ_ln f0": nf(s["f0_curves_sigma_ln"]), "T0 per curve, lognormal mean (s)": nf(s["T0_curves_lnmean_s"]),
            "f0 per curve, normal mean ± std (Hz)": (f"{s['f0_curves_mean_Hz']:.3f} ± {s['f0_curves_std_Hz']:.3f}"
                                                    if np.isfinite(s["f0_curves_std_Hz"]) else None),
            "secondary peak (Hz)": nf(s["f_sec_Hz"]),
            "lowest clear peak (Hz)": nf(s["f_low_Hz"]),
            "SESAME reliable": "n/a" if single else s["sesame_reliable"],
            "SESAME clear peak": "n/a" if single else s["sesame_clear"],
            "settings": f"H {h_txt}, KO b {cfg.ko_b:g}, {cfg.f_min:g}-{cfg.f_max:g} Hz",
        }

    # ---- azimuthal HVSR (ambient noise): H/V in every horizontal direction
    if mode.startswith("Ambient") and results.get("MHVSR", (None,))[0] is not None:
        st.divider()
        st.subheader("Azimuthal variability (MHVSR)")
        c1, c2, c3 = st.columns([1, 1, 2])
        az_step = c1.selectbox("Azimuth step (°)", [5, 10, 15, 30], index=1, key="az_step")
        az_view = c2.radio("View", ["Heat map", "3D surface"], horizontal=True, key="az_view")
        run_az = c3.checkbox("Compute H/V for every direction 0–180° (takes a few seconds per record)", False,
                             key="az_run")
        if run_az:
            az_key = (tuple(labels[i] for i in use), repr(cfg), calib, do_detrend, band, despike, az_step)
            az, az_st = azimuthal_cached(tuple(proc[i] for i in use), tuple(records[i].fs for i in use), cfg,
                                         float(az_step), az_key)
            tb = pd.DataFrame(az_st["table"])
            ok = tb["f0_Hz"].notna()
            if az_view == "3D surface":
                # 3D axes have no reliable log type, so the frequency axis is log10(f) with Hz tick labels
                fok = np.isfinite(az_st["hv"]).any(axis=0)
                lf = np.log10(az_st["freqs"][fok])
                ticks = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lf[0] <= np.log10(v) <= lf[-1]]
                fig = go.Figure(go.Surface(
                    x=lf, y=az, z=az_st["hv"][:, fok], colorscale="Viridis", colorbar=dict(title="H/V"),
                    customdata=np.broadcast_to(az_st["freqs"][fok], az_st["hv"][:, fok].shape),
                    hovertemplate="f %{customdata:.3f} Hz<br>azimuth %{y}°<br>H/V %{z:.2f}<extra></extra>"))
                fig.add_trace(go.Scatter3d(x=np.log10(tb.loc[ok, "f0_Hz"]), y=tb.loc[ok, "azimuth_deg"],
                                           z=tb.loc[ok, "A0"] * 1.02, mode="markers", name="f0 of the mean curve",
                                           marker=dict(color="white", size=4, line=dict(color="black", width=1))))
                fig.update_layout(scene=dict(
                    xaxis=dict(title="Frequency (Hz)", tickvals=np.log10(ticks), ticktext=[f"{v:g}" for v in ticks]),
                    yaxis=dict(title="Azimuth (°)", dtick=30), zaxis=dict(title="H/V"),
                    aspectmode="manual", aspectratio=dict(x=1.7, y=1.1, z=0.75),
                    camera=dict(eye=dict(x=1.05, y=-1.45, z=0.75))),
                    height=620, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
            else:
                fig = go.Figure(go.Heatmap(x=az_st["freqs"], y=az, z=az_st["hv"], colorscale="Viridis",
                                           colorbar=dict(title="H/V"), zsmooth="best",
                                           hovertemplate="f %{x:.3f} Hz<br>azimuth %{y}°<br>H/V %{z:.2f}"
                                                         "<extra></extra>"))
                fig.add_trace(go.Scatter(x=tb.loc[ok, "f0_Hz"], y=tb.loc[ok, "azimuth_deg"], mode="markers",
                                         marker=dict(color="white", size=7, line=dict(color="black", width=1)),
                                         name="f0 of the mean curve"))
                fig.update_layout(xaxis=dict(type="log", title="Frequency (Hz)"),
                                  yaxis=dict(title="Azimuth (° clockwise from N)", dtick=30),
                                  height=430, margin=dict(l=50, r=10, t=10, b=40), legend=dict(x=0.01, y=1.08,
                                                                                           orientation="h"))
            chart(st, fig)
            fa = az_st["f0_all"]
            m = st.columns(4)
            m[0].metric("f0, all azimuths (Hz)", f"{fa['f0_lnmean_Hz']:.3f}" if np.isfinite(fa["f0_lnmean_Hz"])
                        else "no clear peak")
            m[1].metric("σ_ln f0", f"{fa['f0_sigma_ln']:.3f}" if np.isfinite(fa["f0_sigma_ln"]) else "–")
            m[2].metric("T0 (s)", f"{fa['T0_lnmean_s']:.3f}" if np.isfinite(fa["T0_lnmean_s"]) else "–")
            a0s = tb["A0"].dropna()
            m[3].metric("A0 max / min over azimuth", f"{a0s.max() / a0s.min():.2f}" if len(a0s) > 1 else "–")
            show = tb.copy()
            for col in ("f0_Hz", "f0_lnmean_Hz", "f0_sigma_ln"):
                show[col] = show[col].map(lambda v: f"{v:.3f}" if np.isfinite(v) else "–")
            show["A0"] = show["A0"].map(lambda v: f"{v:.2f}" if np.isfinite(v) else "–")
            st.dataframe(show.rename(columns={"azimuth_deg": "azimuth (°)", "f0_Hz": "f0 of mean curve (Hz)",
                                              "n_kept": "windows kept", "f0_lnmean_Hz": "f0 per window, lognormal (Hz)",
                                              "f0_sigma_ln": "σ_ln f0"}), hide_index=True, width="stretch")
            st.caption("Each window's horizontals are rotated to every azimuth (h = N·cos θ + E·sin θ, clockwise from "
                       "north; 0° = N-S, 90° = E-W, 180° = 0°). Per azimuth: Cox et al. (2020) rejection, lognormal "
                       "mean curve, f0 and A0. 'All azimuths' pools the per-window f0 of every azimuth with equal "
                       "weight per azimuth. A strong change of A0 or f0 with azimuth points to 2D/3D site effects "
                       "or a directional noise source.")
            hv_df = pd.DataFrame(az_st["hv"].T, columns=[f"az_{a:g}" for a in az])
            hv_df.insert(0, "freq_Hz", az_st["freqs"])
            meta_az = (f"# azimuthal MHVSR; seismoanalytic {__version__}; records: {'; '.join(labels[i] for i in use)}; "
                       f"KO b {cfg.ko_b:g}; window {cfg.noise_win_s:g} s; step {az_step} deg; "
                       f"f0 all azimuths {fa['f0_lnmean_Hz']:.4g} Hz, sigma_ln {fa['f0_sigma_ln']:.4g}\n")
            c1, c2 = st.columns(2)
            c1.download_button("Download f0 per azimuth (CSV)", meta_az + tb.to_csv(index=False),
                               file_name="azimuthal_f0.csv")
            c2.download_button("Download H/V curves per azimuth (CSV)", meta_az + hv_df.to_csv(index=False),
                               file_name="azimuthal_hv_curves.csv")

    # ---- spatial HVSR: f0 statistics over an area from several stations, weighted by Voronoi cell area
    if mode.startswith("Ambient") and len(per_sta) >= 2:
        st.divider()
        st.subheader("Spatial HVSR (several stations over an area)")
        st.caption("Each station is processed on its own (its selected records pooled), then the site-wide f0 is "
                   "weighted by the area each station represents: its Voronoi cell inside the convex hull of the "
                   "stations (after Cheng, Hallal, Vantassel & Cox 2021). Clustered stations then do not dominate. "
                   "Meaningful for stations on one site or basin; stations tens of km apart sample different sites.")
        sta_res = {}
        for sta, cs in per_sta.items():
            r_ = site_stats(cs, cfg.noise_win_s, cfg) if cs else None
            if r_ is not None:
                sta_res[sta] = r_[0]
        sp_file = st.file_uploader("Station coordinates CSV (columns station, lat, lon), or type them below",
                                   type=["csv"], key="sp_coords")
        known = {}
        if sp_file is not None:
            cdf = pd.read_csv(sp_file)
            cdf.columns = [c.lower().strip() for c in cdf.columns]
            known = {str(r.station): (float(r.lat), float(r.lon)) for r in cdf.itertuples()}
            # a keyed number_input keeps its old value, so push a newly uploaded file into the widget state once
            if st.session_state.get("sp_coords_sig") != (sp_file.name, sp_file.size):
                st.session_state["sp_coords_sig"] = (sp_file.name, sp_file.size)
                for sta, (la, lo) in known.items():
                    st.session_state[f"sp_lat_{sta}"], st.session_state[f"sp_lon_{sta}"] = la, lo
        sp_coords = {}
        for sta in sta_res:
            c1, c2 = st.columns(2)
            la, lo = known.get(sta, (0.0, 0.0))
            sp_coords[sta] = (coord_input(c1, f"{sta} latitude", -90.0, 90.0, la, "%.5f", f"sp_lat_{sta}"),
                              coord_input(c2, f"{sta} longitude", -180.0, 180.0, lo, "%.5f", f"sp_lon_{sta}"))
        c1, c2 = st.columns(2)
        sp_kind = c1.radio("Station f0 used", ["Statistical (lognormal mean and σ of each station's window f0)",
                                               "Deterministic (f0 of each station's mean curve)"], key="sp_kind")
        sp_buf = c2.slider("Boundary: convex hull enlarged by (%)", 0, 50, 10, key="sp_buf")
        ll = np.array(list(sp_coords.values()))
        if len(sta_res) < 2:
            st.info("Fewer than two stations have an H/V result.")
        elif len({tuple(v) for v in ll}) < len(ll) or np.all(ll == 0):
            st.info("Enter a different latitude and longitude for every station to compute the spatial statistics.")
        else:
            stas = list(sta_res)
            xy = local_xy_km(ll[:, 0], ll[:, 1])
            w, pts, owner, poly = voronoi_weights(xy, sp_buf / 100.0)
            stat = sp_kind.startswith("Statistical")
            if stat:
                mu = np.log([sta_res[s_]["f0_curves_lnmean_Hz"] for s_ in stas])
                sg = np.array([sta_res[s_]["f0_curves_sigma_ln"] for s_ in stas])
            else:
                mu, sg = np.log([sta_res[s_]["f0_Hz"] for s_ in stas]), np.zeros(len(stas))
            sp = spatial_f0(mu, sg, w, stat)
            eq = spatial_f0(mu, sg, np.ones(len(stas)), stat)
            m = st.columns(4)
            m[0].metric("Area-weighted f0 (Hz)", f"{sp['f0_Hz']:.3f}", help="Lognormal median over the area.")
            m[1].metric("σ_ln f0", f"{sp['sigma_ln']:.3f}")
            m[2].metric("f0 ± 1σ (Hz)", f"{sp['f0_lo_Hz']:.2f} – {sp['f0_hi_Hz']:.2f}")
            m[3].metric("Equal weights f0 (Hz)", f"{eq['f0_Hz']:.3f}", help="Every station counted once.")
            f0_sta = np.exp(mu)
            gx, gy, own = voronoi_raster(xy, poly)
            zz = np.where(own >= 0, f0_sta[np.clip(own, 0, None)], np.nan)
            fig = go.Figure(go.Heatmap(x=gx, y=gy, z=zz, colorscale="Viridis", colorbar=dict(title="f0 (Hz)"),
                                       zmin=np.nanmin(f0_sta), zmax=np.nanmax(f0_sta), hoverinfo="skip"))
            pc = np.vstack([poly, poly[:1]])
            fig.add_trace(go.Scatter(x=pc[:, 0], y=pc[:, 1], mode="lines", line=dict(color="black", width=1),
                                     name="boundary"))
            fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers+text", text=stas, textposition="top center",
                                     textfont=dict(color="black", size=12),
                                     marker=dict(color="red", size=9, line=dict(color="white", width=1)),
                                     name="stations", customdata=np.column_stack([f0_sta, w]),
                                     hovertemplate="%{text}<br>f0 %{customdata[0]:.3f} Hz<br>"
                                                   "area weight %{customdata[1]:.3f}<extra></extra>"))
            fig.update_layout(xaxis=dict(title="East (km)", showgrid=False),
                              yaxis=dict(title="North (km)", scaleanchor="x", showgrid=False),
                              plot_bgcolor="white",
                              height=480, margin=dict(l=50, r=10, t=10, b=40),
                              legend=dict(x=0.01, y=1.06, orientation="h"))
            chart(st, fig)
            sp_tb = pd.DataFrame({"station": stas, "lat": ll[:, 0], "lon": ll[:, 1],
                                  "f0_mean_curve_Hz": [sta_res[s_]["f0_Hz"] for s_ in stas],
                                  "f0_windows_lnmean_Hz": [sta_res[s_]["f0_curves_lnmean_Hz"] for s_ in stas],
                                  "sigma_ln_f0": [sta_res[s_]["f0_curves_sigma_ln"] for s_ in stas],
                                  "windows_kept": [sta_res[s_]["n_kept"] for s_ in stas],
                                  "voronoi_area_weight": w})
            st.dataframe(sp_tb.round(4), hide_index=True, width="stretch")
            meta_sp = (f"# spatial MHVSR; seismoanalytic {__version__}; {'statistical' if stat else 'deterministic'} "
                       f"f0; boundary hull +{sp_buf}%; area-weighted f0 {sp['f0_Hz']:.4g} Hz, sigma_ln "
                       f"{sp['sigma_ln']:.4g}; equal-weight f0 {eq['f0_Hz']:.4g} Hz; H {h_txt}, KO b {cfg.ko_b:g}\n")
            st.download_button("Download spatial f0 table (CSV)", meta_sp + sp_tb.to_csv(index=False),
                               file_name="spatial_f0.csv")
            st.caption("Area-weighted lognormal statistics of the mixture ln f0 ~ Σ wᵢ N(μᵢ, σᵢ²): mean Σ wᵢ μᵢ, "
                       "variance Σ wᵢ (σᵢ² + (μᵢ − μ)²); σᵢ = 0 in the deterministic case. Cell areas from 40 000 "
                       "points inside the boundary assigned to the nearest station (local flat projection).")

    # ---- one table with every result computed in this session, to compare methods and settings
    if summary_rows:
        st.divider()
        st.subheader("All results")
        st.caption("Every method you run is added here, so switching between ambient noise and earthquake, or "
                   "changing settings, builds a comparison. Rows are replaced when the same method, station, "
                   "number of records and settings are run again.")
        tab = pd.DataFrame(list(summary_rows.values()))
        st.dataframe(tab, hide_index=True, width="stretch")
        c1, c2 = st.columns([1, 5])
        c1.download_button("Download table (CSV)", tab.to_csv(index=False), file_name="hvsr_results.csv")
        if c2.button("Clear table"):
            summary_rows.clear()
            st.rerun()

# ------------------------------------------------------------------ 5. diffuse field
with tab_diff:
    st.subheader("Diffuse-field H/V (ambient noise)")
    st.caption("Under the diffuse-field assumption the average energy density of each component is proportional to "
               "the imaginary part of the Green's function at the source point, so H/V(f) = √((⟨P_E⟩ + ⟨P_N⟩) / ⟨P_Z⟩) "
               "with ⟨P⟩ the power spectra averaged over all windows (Sánchez-Sesma et al. 2011). This is the curve a "
               "physics-based inversion for the Vs profile fits. The horizontal is the sum of both energies, so "
               "noise without a site effect gives √2 rather than 1.")
    c1, c2, c3, c4 = st.columns(4)
    df_win = c1.number_input("Window length (s)", 10.0, 600.0, 100.0, key="df_win")
    df_ovl = c2.slider("Overlap", 0.0, 0.9, 0.5, key="df_ovl")
    df_b = c3.number_input("Konno–Ohmachi b", 5.0, 100.0, 20.0, key="df_b")
    df_at = anti_trigger_inputs("df", with_filter=False)
    c1, c2, c3, c4 = st.columns(4)
    df_fmin = c1.number_input("f min (Hz)", 0.01, 5.0, 0.1, key="df_fmin")
    df_fmax = c2.number_input("f max (Hz)", 1.0, 100.0, 25.0, key="df_fmax")
    df_pmin = c3.number_input("Peak search from (Hz)", 0.01, 10.0, 0.1, key="df_pmin")
    df_pmax = c4.number_input("Peak search to (Hz)", 0.5, 100.0, 20.0, key="df_pmax")
    df_use = st.multiselect("Records to use (their windows are pooled: one site)", range(len(records)),
                            default=surface_default(records), format_func=lambda i: labels[i], key="df_use")
    df_cfg = HVSRConfig(ko_b=df_b, f_min=df_fmin, f_max=min(df_fmax, 0.45 * min(r.fs for r in records)),
                        peak_fmin=df_pmin, peak_fmax=df_pmax, noise_win_s=df_win, noise_overlap=df_ovl, **df_at)
    dres = diffuse_cached(tuple(proc[i] for i in df_use), tuple(records[i].fs for i in df_use), df_cfg,
                          (tuple(labels[i] for i in df_use), repr(df_cfg), calib, do_detrend, band, despike)) \
        if df_use else None
    if dres is None:
        st.info("No window long enough and free of transients in the selected records.")
    else:
        m = st.columns(4)
        m[0].metric("f0 (Hz)", f"{dres['f0_Hz']:.3f}" if np.isfinite(dres["f0_Hz"]) else "no clear peak")
        m[1].metric("T0 (s)", f"{1 / dres['f0_Hz']:.3f}" if np.isfinite(dres["f0_Hz"]) else "–")
        m[2].metric("A0 (diffuse field)", f"{dres['A0']:.2f}" if np.isfinite(dres["A0"]) else "–")
        m[3].metric("Windows used / rejected", f"{dres['n_windows']} / {dres['n_rejected']}")
        fig = go.Figure()
        cv = dres["curves"]
        for j in np.random.default_rng(0).permutation(len(cv))[:80]:
            fig.add_trace(go.Scatter(x=dres["freqs"], y=cv[j], mode="lines", line=dict(color="rgba(120,120,120,0.25)",
                                     width=0.7), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=dres["freqs"], y=dres["hi"], mode="lines", line=dict(color="black", dash="dash",
                                 width=1), name="per-window ±1σ (lognormal)"))
        fig.add_trace(go.Scatter(x=dres["freqs"], y=dres["lo"], mode="lines", line=dict(color="black", dash="dash",
                                 width=1), showlegend=False))
        fig.add_trace(go.Scatter(x=dres["freqs"], y=dres["hv"], mode="lines", line=dict(color="#C0392B", width=3),
                                 name="diffuse-field H/V √((⟨P_E⟩+⟨P_N⟩)/⟨P_Z⟩)"))
        fig.add_hline(y=np.sqrt(2), line=dict(color="gray", dash="dot", width=1),
                      annotation_text="√2 (no site effect)", annotation_position="bottom right")
        if np.isfinite(dres["f0_Hz"]):
            fig.add_trace(go.Scatter(x=[dres["f0_Hz"]], y=[dres["A0"]], mode="markers", name="f0",
                                     marker=dict(symbol="diamond", size=11, color="#27AE60",
                                                 line=dict(color="black", width=1))))
        fig.update_layout(xaxis=dict(type="log", title="Frequency (Hz)"), yaxis=dict(title="H/V (diffuse field)"),
                          height=460, margin=dict(l=50, r=10, t=10, b=40), legend=dict(x=0.01, y=1.1,
                                                                                    orientation="h"))
        chart(st, fig)
        df_out = pd.DataFrame({"freq_Hz": dres["freqs"], "hv_diffuse_field": dres["hv"],
                               "per_window_lo": dres["lo"], "per_window_hi": dres["hi"],
                               "per_window_sigma_ln": dres["sigma_ln"]})
        meta_df = (f"# diffuse-field H/V (Sanchez-Sesma et al. 2011); seismoanalytic {__version__}; records: "
                   f"{'; '.join(labels[i] for i in df_use)}; window {df_win:g} s, overlap {df_ovl:g}; KO b {df_b:g} on "
                   f"power spectra; windows {dres['n_windows']}; f0 {dres['f0_Hz']:.4g} Hz, A0 {dres['A0']:.4g}\n")
        st.download_button("Download diffuse-field H/V (CSV)", meta_df + df_out.dropna().to_csv(index=False),
                           file_name="hv_diffuse_field.csv")
        st.divider()
        st.subheader("Depth and Vs profile")
        c1, c2 = st.columns([1, 3])
        vs_l = c1.number_input("Average Vs of the soil layer (m/s)", 50.0, 3000.0, 300.0, key="df_vs")
        if np.isfinite(dres["f0_Hz"]):
            c2.metric("Depth to the impedance contrast H = Vs / (4 f0)", f"{depth_from_f0(dres['f0_Hz'], vs_l):.1f} m")

    # ---- inversion of an H/V curve for the Vs profile and a Vs30 range
    st.divider()
    st.subheader("Inversion: Vs profile and Vs30 range")
    st.caption("Forward model: diffuse-field theory for earthquake body waves (Kawase, Sánchez-Sesma & Matsushima 2011): "
               "H/V = √(α_HS/β_HS)·|TF_S|/|TF_P|, with the 1-D transfer functions of vertically incident S and P waves "
               "(Thomson–Haskell, with damping); Vp from Vs and Poisson's ratio. Random search, then refinement around "
               "all acceptable models; every model within the acceptance misfit counts. HVSR inversion is non-unique: "
               "quote the range, not the best Vs30. A surface H/V curve does not change when every thickness and "
               "velocity is scaled by the same factor, so known layers (MASW, borehole) are the best constraint. "
               "**Validated method** (default): 3, 4 and 5 layers pooled, wide limits and a Vs30 model error "
               "σ = 0.40. On 20 KiK-net sites it had never seen (earthquake H/V at the surface), the measured Vs30 "
               "was inside the 68 % range at 17 and inside the 90 % range at 19; median inverted / measured 0.93. "
               "Known biases: soft sites (Vs30 < 250 m/s) can come out too high, rock (class B) about 25 % too low.")
    inv_src = {}
    for name, (res_, _) in results.items():
        if res_ is not None:
            inv_src[f"Tab 4 · {name}"] = ("EHVSR" if name.startswith("EHVSR") else "MHVSR", res_[0], res_[1])
    if dres is not None:
        inv_src["Tab 5 · diffuse-field H/V (ambient noise)"] = ("DF", dres, dres)
    inv_src["Upload a curve (CSV: freq_Hz, hv, and sigma_ln or std)"] = ("CSV", None, None)
    names = list(inv_src)
    pref = next((i for i, n in enumerate(names) if "EHVSR" in n), 0)
    # The choice is remembered between reruns. When the list gains curves (e.g. after switching tab 4 to
    # Earthquake) and the remembered choice was the only option then, or a curve that no longer exists, move it to
    # the preferred curve instead of staying on "Upload a curve".
    prev_names = st.session_state.get("_inv_src_names")
    cur = st.session_state.get("inv_src")
    if cur is not None and (cur not in names or (prev_names is not None and len(prev_names) == 1
                                                 and len(names) > 1 and cur == prev_names[0])):
        st.session_state["inv_src"] = names[pref]
    st.session_state["_inv_src_names"] = names
    src = st.selectbox("Curve to invert", names, index=None if "inv_src" in st.session_state else pref,
                       key="inv_src",
                       help="The forward model is for earthquake (S-wave) H/V, so an EHVSR curve from tab 4 "
                            "(method Earthquake) is preferred.")
    kind, s_, d_ = inv_src[src]
    f_obs = hv_obs = sig_obs = None
    if kind == "CSV":
        up = st.file_uploader("H/V curve CSV", type=["csv", "txt"], key="inv_csv")
        if up is not None:
            cdf = pd.read_csv(up, comment="#", sep=None, engine="python")
            cdf.columns = [c.lower().strip() for c in cdf.columns]
            fcol = next(c for c in cdf.columns if c.startswith("freq"))
            hcol = next(c for c in cdf.columns if c in ("hv", "h/v", "hv_mean", "hv_lognormal_mean", "average")
                        or c.startswith("hv"))
            f_obs, hv_obs = cdf[fcol].to_numpy(float), cdf[hcol].to_numpy(float)
            if "sigma_ln" in cdf:
                sig_obs = cdf["sigma_ln"].to_numpy(float)
            elif "std" in cdf:
                sig_obs = cdf["std"].to_numpy(float) / hv_obs
            else:
                sig_obs = np.full(len(f_obs), np.nan)
            ok = np.isfinite(hv_obs) & (hv_obs > 0)
            f0_obs = float(f_obs[ok][np.argmax(hv_obs[ok])])
            lo_obs, hi_obs = hv_obs * np.exp(-np.nan_to_num(sig_obs)), hv_obs * np.exp(np.nan_to_num(sig_obs))
    else:
        f_obs, hv_obs, lo_obs, hi_obs = d_["freqs"], d_["hv"], d_["lo"], d_["hi"]
        with np.errstate(divide="ignore", invalid="ignore"):
            sig_obs = 0.5 * np.log(hi_obs / lo_obs)          # = σ_ln for lognormal statistics
        f0_obs = s_["f0_Hz"]
        if kind == "EHVSR" and s_.get("n_kept", 0) < 3:
            st.warning(f"Only {s_.get('n_kept', 0)} event(s): an EHVSR curve for inversion needs at least 3 events, "
                       "otherwise the curve reflects the source more than the site.")
    if kind in ("MHVSR", "DF"):
        st.warning("This is an ambient-noise curve. The forward model is for earthquake body waves; noise also "
                   "contains surface waves. Use the result for f0 (Vs/H), not for the peak amplitude."
                   + (" The diffuse-field curve is the sum of both horizontals (×√2 compared with one component)."
                      if kind == "DF" else ""))
    if f_obs is not None and np.isfinite(f0_obs):
        inv_method = st.radio(
            "Method", INV_METHODS, key="inv_method",
            help="Validated: the setting tested on 20 KiK-net sites it had never seen (surface earthquake H/V; "
                 "Vs30 inside the 68 % range at 17 of 20 sites, median inverted / measured 0.93). Custom: one "
                 "parametrisation with limits you set, e.g. Table 1 of Pornsopin et al. (2024) for the central "
                 "plain of Thailand, or a top layer fixed by MASW or a borehole. Custom settings are not validated.")
        validated = inv_method == INV_METHODS[0]
        c1, c2, c3, c4 = st.columns(4)
        sensor_z = c2.number_input("Sensor depth (m), 0 = surface", 0.0, 500.0, 0.0, key="inv_z",
                                   help="Borehole sensors see up- and down-going waves: notches in H/V. Enter the "
                                        "installation depth so the forward model is computed at that depth.")
        n_rand = c3.select_slider("Random models (stage 1)", [5000, 10000, 20000, 40000], 20000, key="inv_nrand")
        vs30_sig = c4.number_input(
            "Vs30 model error σ (ln)", 0.0, 1.0, 0.40, 0.05, key="inv_sigma",
            help="Lognormal error added to the Vs30 range for what a 1-D inversion cannot see (non-1-D sites, "
                 "layering, H/V theory). 0.40 = calibrated for surface H/V and confirmed on 20 new KiK-net sites "
                 "(68 % range held the measured Vs30 at 85 % of them). 0 = fit spread only, far too narrow.")
        if validated:
            group = "wide 3/4/5 layers"
            c1.markdown("**Search limits**  \nwide, 3, 4 and 5 layers (KiK-net)")
            with st.expander("Search limits of the validated method"):
                for n_ in INV_LAYERS:
                    wb = wide_bounds(n_)
                    st.markdown(f"**{n_} layers over a half-space**")
                    st.dataframe(limits_table(wb), hide_index=True, width="stretch")
                st.caption("Top layer ≥ 80 m/s and ≥ 2 m. The three parametrisations are inverted separately; "
                           "those whose best misfit is within 25 % of the best are pooled with equal weight, so the "
                           "Vs30 range also covers the choice of layering.")
            bounds = wide_bounds(INV_LAYERS[0])
        else:
            g_names = list(TABLE1_PORNSOPIN2024) + [f"wide, {n_} layers" for n_ in INV_LAYERS]
            group = c1.selectbox("Search limits (preset)", g_names, index=g_names.index(group_for(f0_obs)),
                                 key="inv_group",
                                 help=f"Table 1 groups of Pornsopin et al. (2024) by f0 (this curve: {f0_obs:.3f} Hz) "
                                      "or the wide KiK-net limits; edit the table below.")
            t1 = (wide_bounds(int(group.split(", ")[1].split()[0])) if group.startswith("wide")
                  else TABLE1_PORNSOPIN2024[group])
            tdf = limits_table(t1)
            lim = st.session_state.get("_inv_limits_loaded")
            if lim and lim.get("group") == group and isinstance(lim.get("rows"), dict):
                try:
                    tdf = pd.DataFrame(lim["rows"])[list(tdf.columns)]
                except (KeyError, ValueError):
                    pass
            st.caption("To use a MASW or borehole profile, narrow the top layer(s) to the measured thickness and "
                       "Vs (for example ±10 %). This is the way to handle soft surface layers, which surface H/V "
                       "alone cannot resolve.")
            tdf = st.data_editor(tdf, hide_index=True, disabled=["layer"],
                                 key=f"inv_table_{group}_{st.session_state.get('_cfg_n', 0)}", width="stretch")
            st.session_state["_inv_limits"] = {"group": group, "rows": {
                c: [None if (isinstance(x, float) and np.isnan(x)) else (x.item() if isinstance(x, np.generic) else x)
                    for x in tdf[c]] for c in tdf.columns}}
            nl_t = len(tdf) - 1
            bounds = {"h": [(float(a), float(b)) for a, b in tdf[["h_min (m)", "h_max (m)"]].to_numpy()[:nl_t]],
                      "vs": [(float(a), float(b)) for a, b in tdf[["Vs_min (m/s)", "Vs_max (m/s)"]].to_numpy()],
                      "rho": [(float(a), float(b)) for a, b in tdf[["rho_min (kg/m³)", "rho_max (kg/m³)"]].to_numpy()]}
        with st.expander("Inversion settings"):
            c1, c2, c3, c4 = st.columns(4)
            i_fmin = c1.number_input("Fit from (Hz)", 0.01, 10.0, max(0.2, float(np.nanmin(f_obs))), key="inv_fmin")
            i_fmax = c2.number_input("Fit to (Hz)", 0.5, 100.0, min(20.0, float(np.nanmax(f_obs))), key="inv_fmax")
            i_pw = c3.number_input("Weight of the peak band [f0/2, 2f0]", 1.0, 20.0, 4.0, key="inv_pw")
            i_sf = c4.number_input("σ_ln floor", 0.01, 1.0, 0.10, key="inv_sf")
            c1, c2, c3, c4 = st.columns(4)
            i_ds = c1.number_input("Damping, layers", 0.0, 0.2, 0.02, format="%.3f", key="inv_ds")
            i_dh = c2.number_input("Damping, half-space", 0.0, 0.2, 0.005, format="%.3f", key="inv_dh")
            i_acc = c3.number_input("Accept misfit ≤", 0.1, 10.0, 1.0, key="inv_acc",
                                    help="Misfit 1 = the model stays on average within 1σ of the observed curve. "
                                         "Accepted: misfit ≤ max(this, 1.1 × best).")
            i_inc = c4.checkbox("Vs must increase with depth", False, key="inv_inc")
            i_seed = c1.number_input("Random seed", 0, 9999, 0, key="inv_seed")
            kob_default = {"EHVSR": cfg.ko_b, "MHVSR": cfg.ko_b, "DF": df_b}.get(kind, 0.0)
            i_kob = c2.number_input("Smoothing of the observed curve: Konno–Ohmachi b (0 = none)", 0.0, 200.0,
                                    float(kob_default), key=f"inv_kob_{kind}",
                                    help="The forward model is smoothed the same way before the misfit. Without "
                                         "this, a smoothed (lower, wider) observed peak is fitted by an unsmoothed "
                                         "model peak, which lowers the impedance contrast and raises Vs30. Set from "
                                         "the tab that produced the curve; for an uploaded curve enter the b used.")
            if validated:
                st.caption("The validation used these defaults (fit 0.2–20 Hz, peak weight 4, σ floor 0.10, "
                           "damping 0.02 / 0.005, accept misfit 1, Vs free to decrease, 20 000 random models).")
        icfg = InvConfig(bounds=bounds, fit_fmin=i_fmin, fit_fmax=i_fmax, peak_weight=i_pw, sigma_floor=i_sf,
                         n_random=int(n_rand), damp_soil=i_ds, damp_hs=i_dh, accept_misfit=i_acc,
                         force_increasing_vs=i_inc, sensor_z=sensor_z, seed=int(i_seed), ko_b=float(i_kob))
        cfgs = [replace(icfg, bounds=wide_bounds(n_)) for n_ in INV_LAYERS] if validated else [icfg]
        sig_key = (src, hash(np.nan_to_num(np.asarray(hv_obs, float)).tobytes()), tuple(repr(c) for c in cfgs))
        if st.button("Run inversion", type="primary", key="inv_run"):
            bar = st.progress(0.0, text="Searching models…")
            prog = lambda x: bar.progress(min(1.0, x), text="Searching models…")  # noqa: E731
            if validated:
                res_inv = run_pooled(f_obs, hv_obs, sig_obs, f0_obs, cfgs, progress=prog)
            else:
                res_inv = run_inversion(f_obs, hv_obs, sig_obs, f0_obs, icfg, progress=prog)
            st.session_state["inv_res"] = (sig_key, res_inv)
            bar.empty()
        stored = st.session_state.get("inv_res")
        if stored is None:
            st.info("Set the limits and press Run inversion (about 10 s per parametrisation; the validated method "
                    "runs three).")
        elif stored[0] != sig_key:
            st.info("The curve or the settings changed: press Run inversion again.")
        else:
            ir = stored[1]
            n_best = ir.get("best_n_lay", icfg.n_lay)
            bounds_p = wide_bounds(n_best) if validated else bounds
            icfg_p = replace(icfg, bounds=bounds_p)
            v_rep = widen_vs30(ir["vs30"], vs30_sig) if vs30_sig > 0 else np.asarray(ir["vs30"], float)
            rep = vs30_summary(v_rep)
            m = st.columns(5)
            m[0].metric("Vs30 median (m/s)", f"{rep['vs30_median']:.0f}")
            m[1].metric("Vs30 68 % range (P16–P84)", f"{rep['vs30_p16']:.0f}–{rep['vs30_p84']:.0f}")
            m[2].metric("Vs30 90 % range (P5–P95)", f"{rep['vs30_p05']:.0f}–{rep['vs30_p95']:.0f}")
            m[3].metric("Most likely NEHRP class", max(rep["nehrp_share"], key=rep["nehrp_share"].get))
            m[4].metric("Best misfit", f"{ir['misfit_best']:.2f}",
                        help="Misfit 1 = on average within 1σ of the observed curve.")
            st.markdown("**NEHRP class probabilities:** " + " · ".join(
                f"**{c}** {100 * v:.0f} %" for c, v in rep["nehrp_share"].items()))
            fit_txt = (f"Fit spread alone (no model error): median {ir['vs30_median']:.0f}, P16–P84 "
                       f"{ir['vs30_p16']:.0f}–{ir['vs30_p84']:.0f} m/s")
            lay_txt = ""
            if validated and "runs" in ir:
                lay_txt = " · layers pooled: " + ", ".join(
                    f"{r['n_lay']} ({'kept' if r['kept'] else 'dropped'}, misfit {r['misfit_best']:.2f})"
                    for r in ir["runs"])
            st.caption(f"Ranges include a Vs30 model error σ = {vs30_sig:.2f}. " + fit_txt
                       + f" · {ir['n_accepted']:,} accepted models" + lay_txt
                       + f" · best model Vs30 {ir['vs30_best']:.0f} m/s (one of many equally good models).")
            # ---- what the KiK-net test says about this kind of result
            if not validated:
                st.info("Custom limits: this setting has not been validated. The validated method is the first "
                        "option above.")
            if vs30_sig < 0.4 and kind == "EHVSR":
                st.info("With σ below 0.40 the ranges are narrower than the errors found on the KiK-net test "
                        "sites (surface H/V).")
            if sensor_z > 0:
                st.warning("A borehole curve on its own was not part of the validation. The joint surface + "
                           "borehole method (validation script only) was biased low on the 20 test sites "
                           "(median 0.75 × the measured Vs30).")
            if kind in ("MHVSR", "DF"):
                st.warning("The validation used earthquake H/V. For ambient-noise curves the Vs30 range is not "
                           "validated.")
            if rep["vs30_p16"] < SOFT_P16:
                st.warning("Possibly soft site. On the KiK-net test, surface H/V overestimated Vs30 at 3 of the "
                           "4 sites with measured Vs30 below 250 m/s (by 1.6–2.5×): thin soft surface layers hardly "
                           "change the H/V curve but control Vs30. If the site may have soft clay or loose fill "
                           "near the surface, the true Vs30 can be below this range. Constrain the top layer(s) "
                           "with MASW or a borehole (Custom limits).")
            if rep["vs30_median"] > STIFF_MEDIAN:
                st.info("Stiff site. On the KiK-net test, all six class-B sites (measured 760–1500 m/s) came out "
                        "20–35 % low from surface H/V: if this site is rock, its true Vs30 may be above the median.")
            if ir["misfit_best"] > 2.0:
                st.warning(f"Poor fit (best misfit {ir['misfit_best']:.1f}): the limits may not contain a model "
                           "that explains this curve, or the curve is not a body-wave H/V.")
            if abs(np.log(ir["f0_best_model_Hz"] / f0_obs)) > np.log(1.15):
                st.warning(f"Best model f0 {ir['f0_best_model_Hz']:.2f} Hz vs observed {f0_obs:.2f} Hz: the search "
                           "limits may be too narrow.")
            mods = ir["models"]
            v30m = vs30_of(mods["h"], mods["vs"])                 # Vs30 of the plotted models (best layering)
            nl = mods["h"].shape[1]
            sub = np.arange(len(v30m))[:: max(1, len(v30m) // 120)]
            cmin, cmax = 100.0, 600.0
            cols = sample_colorscale("RdYlBu", list(np.clip((v30m[sub] - cmin) / (cmax - cmin), 0, 1)))
            # H/V fit
            okf = np.isfinite(hv_obs) & (hv_obs > 0)
            fp = np.asarray(f_obs, float)[okf]
            with np.errstate(over="ignore", invalid="ignore"):
                hv_mod = model_hv({k: v[sub] for k, v in mods.items()}, fp, icfg_p)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=np.concatenate([fp, fp[::-1]]),
                                     y=np.concatenate([np.asarray(hi_obs)[okf], np.asarray(lo_obs)[okf][::-1]]),
                                     fill="toself", fillcolor="rgba(150,150,150,0.3)", line=dict(width=0),
                                     name="observed ±1σ", hoverinfo="skip"))
            for k in range(len(sub) - 1, -1, -1):
                fig.add_trace(go.Scatter(x=fp, y=hv_mod[k], mode="lines", line=dict(color=cols[k], width=0.8),
                                         opacity=0.6, showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=fp, y=np.asarray(hv_obs)[okf], mode="lines", line=dict(color="black", width=3),
                                     name="observed"))
            fig.add_trace(go.Scatter(x=fp, y=hv_mod[0], mode="lines", line=dict(color="red", width=2),
                                     name=f"best model (misfit {ir['misfit_best']:.2f})"))
            fig.add_vrect(x0=ir["f_fit"].min(), x1=ir["f_fit"].max(), fillcolor="gold", opacity=0.07, line_width=0)
            fig.add_vline(x=f0_obs, line=dict(color="red", dash="dash", width=1))
            fig.update_layout(xaxis=dict(type="log", title="Frequency (Hz)"), yaxis=dict(title="H/V"), height=400,
                              margin=dict(l=50, r=10, t=30, b=40), legend=dict(x=0.01, y=1.1, orientation="h"))
            st.markdown(f"**{src}: observed curve and the fitted curves of accepted models, coloured by Vs30** "
                        f"(shaded: fitted band; dashed: observed f0{'; best layering: ' + str(nl) + ' layers' if validated else ''})")
            chart(st, fig)
            # Vs, Vp and density profiles
            zmax = float(min(400.0, max(200.0, 1.3 * sum(b for _, b in bounds_p["h"]))))
            lim_lab = f"wide, {nl} layers" if validated else f"group {group}"
            fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.04,
                                subplot_titles=[f"Vs, limits: {lim_lab}", "Vp", "Density"])
            for c, (key, lab) in enumerate([("vs", "Vs (m/s)"), ("vp", "Vp (m/s)"), ("rho", "Density (kg/m³)")], 1):
                z_e, lo_e, hi_e = envelope(bounds_p, key, icfg.nu_range, zmax)
                fig.add_trace(go.Scatter(x=np.concatenate([lo_e, hi_e[::-1]]), y=np.concatenate([z_e, z_e[::-1]]),
                                         fill="toself", fillcolor="rgba(200,200,200,0.35)", line=dict(width=0),
                                         showlegend=False, hoverinfo="skip"), 1, c)
                for xe in (lo_e, hi_e):
                    fig.add_trace(go.Scatter(x=xe, y=z_e, mode="lines", line=dict(color="red", width=2),
                                             showlegend=(c == 1 and xe is lo_e), name="search limits"), 1, c)
                for k in range(len(sub) - 1, -1, -1):
                    v, z = step_profile(mods["h"][sub[k]], mods[key][sub[k]], zmax)
                    fig.add_trace(go.Scatter(x=v, y=z, mode="lines", line=dict(color=cols[k], width=1), opacity=0.6,
                                             showlegend=False, hoverinfo="skip"), 1, c)
                v, z = step_profile(mods["h"][0], mods[key][0], zmax)
                fig.add_trace(go.Scatter(x=v, y=z, mode="lines", line=dict(color="black", width=3.5),
                                         name=f"best model (Vs30 {ir['vs30_best']:.0f} m/s)", showlegend=(c == 1)),
                              1, c)
                fig.update_xaxes(title_text=lab, row=1, col=c)
            fig.add_hline(y=30, line=dict(color="black", dash="dash", width=1), row=1, col=1)
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, marker=dict(
                colorscale="RdYlBu", cmin=cmin, cmax=cmax, color=[cmin], colorbar=dict(title="Vs30 (m/s)"))))
            fig.update_yaxes(autorange=False, range=[zmax, 0], title_text="Depth (m)", row=1, col=1)
            fig.update_yaxes(autorange=False, range=[zmax, 0])
            fig.update_layout(height=620, margin=dict(l=50, r=10, t=40, b=40),
                              legend=dict(x=0.01, y=-0.12, orientation="h"))
            chart(st, fig)
            # Vs30 distribution and misfit vs Vs30
            c1, c2 = st.columns(2)
            fig = go.Figure(go.Histogram(x=v_rep, nbinsx=50, marker_color="steelblue", name="Vs30"))
            fig.add_vrect(x0=rep["vs30_p16"], x1=rep["vs30_p84"], fillcolor="orange", opacity=0.2, line_width=0,
                          annotation_text="68 % range", annotation_position="top left")
            fig.add_vline(x=rep["vs30_median"], line=dict(color="orange", width=3))
            fig.add_vline(x=ir["vs30_best"], line=dict(color="red", dash="dash", width=1.5))
            for cl, lo_, _ in NEHRP:
                if v_rep.min() < lo_ < v_rep.max():
                    fig.add_vline(x=lo_, line=dict(color="gray", dash="dot", width=1),
                                  annotation_text=f"{'EDCBA'['EDCBA'.index(cl) - 1]} | {cl}",
                                  annotation_position="top")
            fig.update_layout(xaxis_title="Vs30 (m/s)", yaxis_title="samples", height=360, showlegend=False,
                              margin=dict(l=50, r=10, t=30, b=40))
            c1.markdown(f"**Vs30 distribution** (accepted models{' of all kept layerings' if validated else ''}"
                        f"{f', with model error σ = {vs30_sig:.2f}' if vs30_sig > 0 else ''}): median "
                        f"{rep['vs30_median']:.0f} (orange), best model {ir['vs30_best']:.0f} (red dashed)")
            chart(c1, fig)
            fig = go.Figure()
            okc = np.isfinite(ir["cloud_misfit"])
            fig.add_trace(go.Scattergl(x=ir["cloud_vs30"][okc], y=ir["cloud_misfit"][okc], mode="markers",
                                       marker=dict(size=3, color="rgba(150,150,150,0.35)"), name="evaluated"))
            fig.add_trace(go.Scattergl(x=v30m, y=ir["misfit"], mode="markers", marker=dict(size=4, color="steelblue"),
                                       name="accepted"))
            fig.update_layout(xaxis_title="Vs30 (m/s)", yaxis=dict(type="log", title="misfit", tickvals=[1, 2, 3, 5, 10, 20, 50, 100, 200],
                                                        ticktext=["1", "2", "3", "5", "10", "20", "50", "100", "200"]), height=360,
                              margin=dict(l=50, r=10, t=30, b=40), legend=dict(x=0.01, y=1.1, orientation="h"))
            c2.markdown(f"**Misfit against Vs30**{f' ({nl}-layer models)' if validated else ''} "
                        "(a flat floor = Vs30 poorly constrained)")
            chart(c2, fig)
            keep = slice(0, 5000)
            acc_df = pd.DataFrame({**{f"h{j + 1}_m": mods["h"][keep, j] for j in range(nl)},
                                   **{f"vs{j + 1}": mods["vs"][keep, j] for j in range(nl + 1)},
                                   **{f"vp{j + 1}": mods["vp"][keep, j] for j in range(nl + 1)},
                                   **{f"rho{j + 1}": mods["rho"][keep, j] for j in range(nl + 1)},
                                   "misfit": ir["misfit"][keep], "vs30": v30m[keep]})
            meth_txt = ("validated method: 3/4/5 layers pooled, wide limits" if validated
                        else f"custom limits: {group} (as edited)")
            meta_inv = (f"# HVSR inversion (Kawase et al. 2011 forward model); seismoanalytic {__version__}; curve: {src}; "
                        f"f0 {f0_obs:.4g} Hz; {meth_txt}; Vs30 model error sigma {vs30_sig:g}; "
                        f"sensor depth {sensor_z:g} m; fit {i_fmin:g}-{i_fmax:g} Hz; {ir['n_accepted']} accepted; "
                        f"Vs30 median {rep['vs30_median']:.0f}, P16-P84 {rep['vs30_p16']:.0f}-{rep['vs30_p84']:.0f}, "
                        f"P5-P95 {rep['vs30_p05']:.0f}-{rep['vs30_p95']:.0f} m/s; NEHRP "
                        + " ".join(f"{c}:{v:.2f}" for c, v in rep["nehrp_share"].items()) + "\n")
            c1, c2 = st.columns(2)
            c1.download_button(f"Download accepted models (CSV, best first{f', {nl} layers' if validated else ''})",
                               meta_inv + acc_df.round(2).to_csv(index=False),
                               file_name="inversion_accepted_models.csv")
            summ = pd.DataFrame([{k: rep[k] for k in ("vs30_median", "vs30_p16", "vs30_p84", "vs30_p05", "vs30_p95")}
                                 | {f"P_{c}": v for c, v in rep["nehrp_share"].items()}
                                 | {"vs30_sigma": vs30_sig, "fit_only_median": ir["vs30_median"],
                                    "fit_only_p16": ir["vs30_p16"], "fit_only_p84": ir["vs30_p84"],
                                    "vs30_best": ir["vs30_best"], "misfit_best": ir["misfit_best"],
                                    "n_accepted": ir["n_accepted"], "f0_best_model_Hz": ir["f0_best_model_Hz"],
                                    "method": meth_txt, "curve": src, "f0_obs_Hz": f0_obs,
                                    "sensor_depth_m": sensor_z}])
            c2.download_button("Download Vs30 summary (CSV)", meta_inv + summ.to_csv(index=False),
                               file_name="inversion_vs30_summary.csv")
    elif kind == "CSV":
        st.info("Upload a curve to invert.")
    else:
        st.info("This curve has no clear f0, so the search limits cannot be chosen.")

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown(f"""
**Seismo Analytic {__version__}** computes horizontal-to-vertical spectral ratios from 3-component records.

**Input**: MiniSEED, SAC, GCF, GSE2, K-NET, SEISAN and the other ObsPy formats (in counts: divided by the calibration
factor); SESAME ASCII (SAF); PEER .AT2 (g, converted to m/s²; horizontals rotated to north and east); TSPAIR; text.

**Method (default settings)**
- Ambient-noise windows (100 s, 50 % overlap) are chosen with the STA/LTA anti-trigger of SESAME (2004), as in
  Geopsy: the ratio of the 1-s and 30-s trailing averages of the absolute amplitude must stay within 0.2–2.5 on E,
  N and Z (optionally on a band-pass filtered copy); windows are placed in the clean stretches. Alternatives: a
  1-s RMS burst check on fixed windows, or none.
- Spectra: 5 % Tukey taper, FFT, Konno & Ohmachi (1998) smoothing with b = 20, applied from the FFT bins
  to a log-spaced grid of 250 frequencies (0.05–25 Hz).
- Horizontal component (definitions of Albarello & Lunedei 2013): geometric mean √(E·N) by default; arithmetic
  mean (E+N)/2, quadratic mean = squared average √((E²+N²)/2), vector summation = total horizontal energy
  √(E²+N²), maximum horizontal value max(E, N), RotDpp (ppth percentile over azimuths 0–180° of the rotated
  horizontal; 50 = RotD50, 100 = RotD100) or a single azimuth.
- Order: E and N are smoothed and then combined (default); optionally combined first and then smoothed (as hvsrpy and
  Geopsy 3),
  which reads about 7 % lower for random noise. Validated against hvsrpy 2.1: see validation/README.md.
- Mean curve: lognormal (geometric mean ×/÷ e^σ, default) or normal (mean ± σ). f0 of the individual curves:
  lognormal or normal mean ± 1σ (red band). Optional reference curve √(⟨H²⟩/⟨V²⟩) from window-averaged powers
  (Albarello & Lunedei 2013, procedure 'a').
- Azimuthal HVSR (ambient noise): H/V of the horizontals rotated to every azimuth (clockwise from north), with
  f0 and A0 per azimuth and f0 statistics pooled over all azimuths; heat map or 3D surface.
- Spatial HVSR (two or more stations): each station's f0 weighted by the area of its Voronoi cell inside the
  convex hull of the stations (after Cheng et al. 2021), deterministic (mean-curve f0) or statistical (lognormal
  mixture of each station's window f0).
- Diffuse-field H/V (tab 5): √((⟨P_E⟩+⟨P_N⟩)/⟨P_Z⟩) from Konno–Ohmachi smoothed power spectra averaged over all
  windows (Sánchez-Sesma et al. 2011); equals √2 without a site effect.
- Inversion (tab 5): 3 layers over a half-space; earthquake H/V forward model √(α_HS/β_HS)·|TF_S|/|TF_P| (Kawase
  et al. 2011, vertically incident S and P, Thomson–Haskell with damping; optional sensor depth for borehole
  stations); search limits by f0 group from Table 1 of Pornsopin et al. (2024), editable; Vp from Poisson's ratio
  0.2–0.45; uniform random search plus neighbourhood refinement; misfit = weighted RMS of (ln H/V_obs − ln
  H/V_mod)/σ_ln, peak band [f0/2, 2f0] weighted ×4; Vs30 range = percentiles over all accepted models, NEHRP
  classes A–E by Vs30.
- Ambient noise (MHVSR): 100-s windows, 50 % overlap; a window is rejected when its loudest 1-s RMS exceeds
  3 × its median 1-s RMS on any component. Frequencies below 10 cycles per window are masked.
- Earthquakes (EHVSR): S window (60 s) and S + coda window, each masked where the spectral SNR against the
  pre-P noise is below 5 on any component.
- P and S times: automatic picks on the 1–10 Hz band (P: onset of the continuous signal before the strongest
  STA/LTA trigger on Z, refined with the Maeda (1985) AIC; S: AIC on E and N between P and the largest horizontal
  amplitude), or theoretical first P and S for a USGS catalogue event with the iasp91 model (ObsPy TauP).
  The automatic S is the clearest shear onset, usually Sg at regional distances; the theoretical S is the first
  (often weak) Sn. All picks can be edited.
- Statistics: lognormal mean and σ_ln across curves; frequency-domain window rejection after Cox et al. (2020).
  f0 of the individual curves is reported as lognormal (frequency and period) and as normal mean ± std.
- Peaks: clear peaks need H/V ≥ 2 and prominence ≥ 1.25; f0 is the highest clear peak; SESAME (2004) reliability
  and clear-peak criteria are evaluated at f0.

**Ground motion (tab 2)**
- Acceleration from the recorded quantity (derivative of velocity, or the record itself for accelerometers).
- Response spectra: Nigam & Jennings (1969) exact recurrence for piecewise-linear input, 5 % damping,
  100 log-spaced periods 0.01–10 s; PSA = ω²·SD, PSV = ω·SD, plus true SA and SV.
- Horizontal spectra: geometric mean √(NS·EW), envelope max(NS, EW), GMRotD50 and GMRotI50
  (Boore et al. 2006; 0–179° in 1° steps).
- Durations: bracketed (Bolt 1973, 0.05 g), uniform, significant D5–95 and D5–75 (Trifunac & Brady 1975).
- Energy: Arias (1970) intensity, CAV (EPRI 1988), CAV5 (threshold 5 cm/s², Kramer & Mitchell 2006), RMS acceleration.
- Spectrum intensities: Housner (1952) SI = ∫PSV dT over 0.1–2.5 s; ASI = ∫PSA dT over 0.1–0.5 s (Von Thun et al. 1988).

**References**
- Albarello, D. & Lunedei, E. (2013). Combining horizontal ambient vibration components for H/V spectral ratio
  estimates. GJI 194, 936–951. https://doi.org/10.1093/gji/ggt130
- Arias, A. (1970). In Seismic Design for Nuclear Power Plants, MIT Press, 438–483.
- Bolt, B. A. (1973). Proc. 5th WCEE, Rome, 884–893.
- Boore, D. M., Watson-Lamprey, J. & Abrahamson, N. A. (2006). Orientation-independent measures of ground motion.
  BSSA 96(4A), 1502–1511. https://doi.org/10.1785/0120050209
- Cheng, T., Hallal, M. M., Vantassel, J. P. & Cox, B. R. (2021). Estimating unbiased statistics for fundamental
  site frequency using spatially distributed HVSR measurements and Voronoi tessellation. J. Geotech.
  Geoenviron. Eng. 147(8), 04021068. https://doi.org/10.1061/(ASCE)GT.1943-5606.0002551
- Cox, B. R., Cheng, T., Vantassel, J. P. & Manuel, L. (2020). A statistical representation and frequency-domain
  window-rejection algorithm for single-station HVSR measurements. GJI 221(3), 2170–2183.
  https://doi.org/10.1093/gji/ggaa119
- EPRI (1988). A criterion for determining exceedance of the operating basis earthquake. NP-5930.
- Housner, G. W. (1952). Spectrum intensities of strong-motion earthquakes. Proc. Symp. Earthquake and Blast Effects.
- Kawase, H., Sánchez-Sesma, F. J. & Matsushima, S. (2011). The optimal use of horizontal-to-vertical spectral
  ratios of earthquake motions for velocity inversions based on diffuse-field theory for plane waves. BSSA
  101(5), 2001–2014. https://doi.org/10.1785/0120100263
- Konno, K. & Ohmachi, T. (1998). Ground-motion characteristics estimated from spectral ratio between horizontal
  and vertical components of microtremor. BSSA 88(1), 228–241. https://doi.org/10.1785/BSSA0880010228
- Kramer, S. L. & Mitchell, R. A. (2006). Ground motion intensity measures for liquefaction hazard evaluation.
  Earthquake Spectra 22(2), 413–438. https://doi.org/10.1193/1.2194970
- Nigam, N. C. & Jennings, P. C. (1969). Calculation of response spectra from strong-motion earthquake records.
  BSSA 59(2), 909–922. https://doi.org/10.1785/BSSA0590020909
- Pornsopin, P., Chaila, S., Promsuk, C., Kamjudpai, C., Pananont, P., Phetkongsakul, K., Rungjaeng, W. &
  Boonchu, N. (2024). Seismic hazard microzonation map for the central plain of Thailand. Progress in Applied
  Science and Technology 14(1), 42–53. https://doi.org/10.60101/past.2024.251551
- Sánchez-Sesma, F. J., Rodríguez, M., Iturrarán-Viveros, U., Luzón, F., Campillo, M., Margerin, L.,
  García-Jerez, A., Suarez, M., Santoyo, M. A. & Rodríguez-Castellanos, A. (2011). A theory for microtremor H/V
  spectral ratio: application for a layered medium. GJI 186(1), 221–225.
  https://doi.org/10.1111/j.1365-246X.2011.05064.x
- SESAME (2004). Guidelines for the implementation of the H/V spectral ratio technique on ambient vibrations.
- Trifunac, M. D. & Brady, A. G. (1975). A study on the duration of strong earthquake ground motion. BSSA 65(3),
  581–626. https://doi.org/10.1785/BSSA0650030581
- Von Thun, J. L. et al. (1988). Earthquake ground motions for design and analysis of dams. ASCE GSP 20, 463–481.

Synthetic demo data are generated, not recorded. Results depend on settings; report them with the CSV header.

**How to cite:** Asadinia, P. (2026). Seismo Analytic (version {__version__}) [software]. MIT licence.
""")
