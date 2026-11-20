"""KiK-net helpers for the borehole validation (scripts/validate_kiknet.py): measured Vs profiles (PS logging),
Vs30 from a profile, wide search limits, and a writer of NIED ASCII files for synthetic tests.

KiK-net (NIED) stations have a surface and a borehole accelerometer; ObsPy reads their ASCII files with channels
NS2/EW2/UD2 (surface) and NS1/EW1/UD1 (borehole) and seismoanalytic.io groups them into separate records
(Record.position "surface" / "borehole", acceleration in m/s²).

NIED's terms of use forbid redistributing their waveform files: keep them outside this repository.
"""
from __future__ import annotations

import io as _io
import re

import numpy as np
import pandas as pd

from .inversion import nehrp

# Search limits for Japanese KiK-net sites, independent of the Thai Table 1 (Pornsopin et al. 2024): a few to tens of
# metres of soil over weathered rock and rock, with enough total thickness (330-420 m) for the deepest KiK-net
# boreholes (~400 m) seen by the surface/borehole ratio. 3, 4 or 5 layers over a half-space; run_pooled() combines
# them. The top layer stays >= 80 m/s and >= 2 m: a 40 m/s floor let thin, poorly resolved soft surface layers pull
# Vs30 down at most of the 12 validation stations (20 Nov 2026 run) without helping the one 50 m/s site (SZOH42).
# Density hardly affects H/V.
_WIDE = {3: dict(h=[(2, 20), (5, 60), (10, 250)],
                 vs=[(80, 600), (150, 1200), (250, 2500), (500, 3500)]),
         4: dict(h=[(2, 15), (3, 30), (5, 80), (10, 250)],
                 vs=[(80, 500), (100, 900), (150, 1800), (250, 2800), (500, 3500)]),
         5: dict(h=[(2, 10), (2, 20), (3, 40), (5, 100), (10, 250)],
                 vs=[(80, 400), (80, 700), (120, 1200), (200, 2000), (300, 3000), (500, 3500)])}


def wide_bounds(n_layers: int = 3) -> dict:
    """Wide search limits for KiK-net sites with n_layers (3, 4 or 5) over a half-space."""
    w = _WIDE[n_layers]
    rho = [(1400, 2200)] * 2 + [(1600, 2600)] * (n_layers - 2) + [(2000, 2800)]
    return {"h": list(w["h"]), "vs": list(w["vs"]), "rho": rho}


WIDE_BOUNDS = wide_bounds(3)

_TOP = re.compile(r"top|from|upper|depth_?1|z_?top", re.I)
_BOT = re.compile(r"bot|to\b|lower|depth_?2|z_?bot", re.I)
_DEPTH = re.compile(r"depth|^z\b|^z_|\bgl\b|\(m\)", re.I)
_VS = re.compile(r"^\s*vs|s[-_ ]?wave|vs\s*\(|shear", re.I)
_VP = re.compile(r"^\s*vp|p[-_ ]?wave|vp\s*\(", re.I)


def _read_nied_soil(lines: list, name: str) -> pd.DataFrame:
    """NIED 'Soil condition data' (station information page, K-NET/KiK-net):

         No Thickness   Depth    Vp       Vs
                (m)       (m)    (m/s)    (m/s)
         1,    2.00,    2.00,  500.00,  130.00
         ...
         5, -------, -------, 4700.00, 2100.00      <- half-space (no thickness / depth)

    Depth is the bottom of each layer. Rows that are not numbered layers (the units row) are skipped."""
    tops, bots, vps, vss = [], [], [], []
    top = 0.0
    for ln in lines[1:]:
        f = [s.strip() for s in ln.split(",")]
        if len(f) < 5 or not f[0].isdigit():
            continue
        num = lambda s: float(s) if re.fullmatch(r"[-+]?\d+(\.\d*)?", s) else np.nan  # noqa: E731
        bot, vp, vs = num(f[2]), num(f[3]), num(f[4])
        if not np.isfinite(vs) or vs <= 0:
            continue
        tops.append(top)
        bots.append(bot)
        vps.append(vp)
        vss.append(vs)
        if np.isfinite(bot):
            top = bot
    if not vss:
        raise ValueError(f"{name}: no layers found in the NIED soil file")
    return pd.DataFrame({"top_m": tops, "bottom_m": bots, "vs_m_s": vss, "vp_m_s": vps})


def read_ps_log(text: str, name: str = "") -> pd.DataFrame:
    """Measured layered profile -> DataFrame(top_m, bottom_m, vs_m_s[, vp_m_s]).

    Accepts CSV / tab / space separated tables with a header row naming the columns, e.g.
      top_m, bottom_m, vs_m_s, vp_m_s          (layers)
      depth_m, vs_m_s                           (depth of the BOTTOM of each layer; first layer starts at 0)
    Column names are matched loosely (top/bottom/depth, Vs/S-wave, Vp/P-wave). Lines starting with '#' are
    comments. A first depth of 0 in a single depth column is read as layer tops instead. Velocities in km/s
    (all < 10) are converted to m/s.
    """
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{name}: empty profile file")
    if re.search(r"thickness", lines[0], re.I) and re.search(r"\bvs\b", lines[0], re.I):
        return _read_nied_soil(lines, name)
    sep ="," if "," in lines[0] else ("\t" if "\t" in lines[0] else r"\s+")
    df = pd.read_csv(_io.StringIO("\n".join(lines)), sep=sep, engine="python")
    cols = list(df.columns)
    pick = lambda rx, excl=(): next((c for c in cols if rx.search(str(c)) and c not in excl), None)  # noqa: E731
    vs_c = pick(_VS)
    vp_c = pick(_VP, (vs_c,))
    top_c = pick(_TOP)
    bot_c = pick(_BOT, (top_c,))
    dep_c = pick(_DEPTH, (top_c, bot_c, vs_c, vp_c))
    if vs_c is None:
        raise ValueError(f"{name}: no Vs column found in {cols}")
    vs = pd.to_numeric(df[vs_c], errors="coerce").to_numpy(float)
    vp = pd.to_numeric(df[vp_c], errors="coerce").to_numpy(float) if vp_c is not None else None
    if top_c is not None and bot_c is not None:
        top = pd.to_numeric(df[top_c], errors="coerce").to_numpy(float)
        bot = pd.to_numeric(df[bot_c], errors="coerce").to_numpy(float)
    elif dep_c is not None or top_c is not None or bot_c is not None:
        d = pd.to_numeric(df[dep_c or top_c or bot_c], errors="coerce").to_numpy(float)
        if d[0] == 0 or (top_c is not None and bot_c is None):            # layer tops
            top, bot = d, np.append(d[1:], np.nan)
        else:                                                           # layer bottoms
            top, bot = np.concatenate([[0.0], d[:-1]]), d
    else:
        raise ValueError(f"{name}: no depth column found in {cols}")
    ok = np.isfinite(top) & np.isfinite(vs) & (vs > 0)
    top, bot, vs = top[ok], bot[ok], vs[ok]
    vp = vp[ok] if vp is not None else None
    if np.nanmax(vs) < 10:                                              # km/s
        vs = vs * 1000
        vp = vp * 1000 if vp is not None and np.nanmax(vp) < 20 else vp
    out = pd.DataFrame({"top_m": top, "bottom_m": bot, "vs_m_s": vs})
    if vp is not None:
        out["vp_m_s"] = vp
    out = out.sort_values("top_m").reset_index(drop=True)
    if out["top_m"].iloc[0] > 0.5:
        raise ValueError(f"{name}: the profile starts at {out['top_m'].iloc[0]:g} m, not at the surface")
    return out


def vs30_from_profile(prof: pd.DataFrame, z: float = 30.0) -> tuple[float, bool, float]:
    """Time-averaged Vs over the top z m: z / sum(h_i / Vs_i). Returns (Vs30, extrapolated, depth covered); when
    the profile ends above z m, its deepest velocity is extended down to z (extrapolated = True)."""
    top = prof["top_m"].to_numpy(float)
    bot = prof["bottom_m"].to_numpy(float).copy()
    vs = prof["vs_m_s"].to_numpy(float)
    covered = float(np.nanmax(np.where(np.isfinite(bot), bot, top)))
    bot[~np.isfinite(bot)] = np.inf                                     # last layer = half-space
    extrap = covered < z and np.isfinite(prof["bottom_m"].to_numpy(float)[-1])
    if extrap:
        bot[-1] = np.inf
    thk = np.clip(np.minimum(bot, z) - np.minimum(top, z), 0, None)
    return float(z / np.sum(thk / vs)), bool(extrap), covered


def profile_steps(prof: pd.DataFrame, zmax: float):
    """(depth, Vs) arrays of a step plot down to zmax."""
    zs, vs = [], []
    for t, b, v in zip(prof["top_m"], prof["bottom_m"], prof["vs_m_s"]):
        b = zmax if not np.isfinite(b) else min(b, zmax)
        if t >= zmax:
            break
        zs += [t, b]
        vs += [v, v]
    if zs and zs[-1] < zmax:
        zs.append(zmax)
        vs.append(vs[-1])
    return np.array(zs), np.array(vs)


# ---------------------------------------------------------------- Zhu et al. (2020) site database and H/V curves
# Zhu, C., Weatherill, G., Cotton, F., Pilz, M., Kwak, D. Y., Kawase, H. (2020). An open-source site database of
# strong-motion stations in Japan: K-NET and KiK-net. V. v1.0.0. GFZ Data Services.
# https://doi.org/10.5880/GFZ.2.1.2020.006 (CC BY 4.0). Downloaded by the user; never committed here.
ZHU_COLUMNS = {"Site Code": "station", "Network": "network", "Prefecture": "prefecture", "Site Name": "site_name",
               "Zborehole": "borehole_depth_m", "VS30": "vs30_log", "VS Inversion": "vs_inversion",
               "Number of Recordings Ne": "n_recordings", "f0, HV": "f0_zhu_Hz", "A0, HV": "A0_zhu",
               "No.of Sign. Peaks": "n_peaks_zhu"}


def read_zhu_site_database(path: str) -> pd.DataFrame:
    """The SiteData sheet of the Zhu et al. (2020) site database (.xlsx): three header rows (group, subgroup,
    column name) and a units row. Returns the columns in ZHU_COLUMNS (renamed) plus latitude and longitude
    (JGD2000). Column names are matched after stripping spaces, so small spacing changes between versions do not
    matter; the first match wins (VS30 of the PS-logging profile comes before the J-SHIS VS30)."""
    raw = pd.read_excel(path, sheet_name="SiteData", header=None)
    names = [re.sub(r"\s+", " ", str(v)).strip() for v in raw.iloc[2]]
    want = {re.sub(r"\s+", " ", k).strip(): v for k, v in ZHU_COLUMNS.items()}
    cols = {}
    for i, n in enumerate(names):
        if n in want and want[n] not in cols.values():
            cols[i] = want[n]
    lat = names.index("Latitude")                      # first Latitude/Longitude pair: JGD2000
    cols[lat], cols[lat + 1] = "latitude", "longitude"
    df = raw.iloc[4:, list(cols)].copy()
    df.columns = list(cols.values())
    for c in df.columns:
        if c not in ("station", "network", "prefecture", "site_name"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["station"]).reset_index(drop=True)


def select_kiknet_stations(db: pd.DataFrame, per_class: int = 3, min_recordings: int = 50,
                           min_borehole_m: float = 100.0, f0_range=(0.8, 12.0), min_A0: float = 3.0) -> pd.DataFrame:
    """Validation stations: KiK-net sites with a logged Vs30, no Vs inversion in the profile, a borehole at least
    min_borehole_m deep, one significant H/V peak (Zhu et al.) inside f0_range with amplitude >= min_A0, and at
    least min_recordings records. Per NEHRP class, the per_class stations with the most recordings."""
    k = db[(db["network"] == "KiK-net") & db["vs30_log"].notna() & (db["vs_inversion"] == 0)
           & (db["borehole_depth_m"] >= min_borehole_m) & (db["n_peaks_zhu"] == 1)
           & db["f0_zhu_Hz"].between(*f0_range) & (db["A0_zhu"] >= min_A0)
           & (db["n_recordings"] >= min_recordings)].copy()
    k["nehrp_log"] = k["vs30_log"].map(nehrp)
    k = k.sort_values(["nehrp_log", "n_recordings"], ascending=[True, False])
    return k.groupby("nehrp_log", group_keys=False).head(per_class).reset_index(drop=True)


def read_zhu_hvsr(text: str) -> dict:
    """An HVSR_D_*.txt file of Zhu et al. (2020): two columns, frequency (Hz) and mean earthquake H/V. Returns
    the same dict shape as hvsr.read_geopsy_hv (freq, hv), so hvsr.compare_curves accepts it."""
    a = np.loadtxt(_io.StringIO(text), ndmin=2)
    return dict(freq=a[:, 0], hv=a[:, 1], lo=None, hi=None, meta={"source": "Zhu et al. (2020)"})


# ---------------------------------------------------------------- synthetic NIED ASCII files (tests and demos)
def write_nied_ascii(path, acc_m_s2: np.ndarray, fs: float, direction: int, station: str, sta_lat: float,
                     sta_lon: float, record_time_jst: str, origin_time_jst: str, ev_lat: float, ev_lon: float,
                     ev_depth_km: float, mag: float, scale=(3920, 6182761)) -> None:
    """Write one K-NET/KiK-net ASCII file in NIED's layout. direction: 1-3 borehole NS/EW/UD, 4-6 surface.
    Times are Japan Standard Time strings 'YYYY/MM/DD hh:mm:ss'; NIED's 15-s logger delay is included, i.e. the
    first sample is 15 s before `record_time_jst`. For SYNTHETIC files only."""
    num, den = scale
    counts = np.round(np.asarray(acc_m_s2) * 100.0 / (num / den)).astype(int)        # m/s² -> gal -> counts
    hdr = [("Origin Time", origin_time_jst), ("Lat.", f"{ev_lat:.3f}"), ("Long.", f"{ev_lon:.3f}"),
           ("Depth. (km)", f"{ev_depth_km:g}"), ("Mag.", f"{mag:.1f}"), ("Station Code", station),
           ("Station Lat.", f"{sta_lat:.4f}"), ("Station Long.", f"{sta_lon:.4f}"), ("Station Height(m)", "100"),
           ("Record Time", record_time_jst), ("Sampling Freq(Hz)", f"{int(fs)}Hz"),
           ("Duration Time(s)", f"{len(counts) / fs:g}"), ("Dir.", str(direction)),
           ("Scale Factor", f"{num}(gal)/{den}"), ("Max. Acc. (gal)", f"{np.abs(acc_m_s2).max() * 100:.3f}"),
           ("Last Correction", record_time_jst), ("Memo.", "")]
    lines = [f"{k:<18}{v}" for k, v in hdr]
    for i in range(0, len(counts), 8):
        lines.append("".join(f"{c:9d}" for c in counts[i:i + 8]))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
