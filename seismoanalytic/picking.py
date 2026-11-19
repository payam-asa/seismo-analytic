"""Automatic P and S arrival picks for one 3-component earthquake record.

P: STA/LTA trigger on the band-passed vertical component, refined with the Akaike information criterion (AIC,
   Maeda 1985) in a window around the trigger.
S: AIC on the band-passed horizontal components, searched between P and the largest horizontal amplitude
   (the S onset comes before the strongest S energy), and only where S - P matches a plausible distance.

Picks are suggestions: the app shows them on the waveforms and lets the user correct them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.signal.windows import tukey


@dataclass
class PickConfig:
    f_low: float = 1.0           # band for picking (Hz): local and regional events
    f_high: float = 10.0
    sta_s: float = 1.0
    lta_s: float = 20.0
    trigger: float = 3.0         # STA/LTA ratio that declares a P candidate
    noise_factor: float = 2.0    # signal starts where the 2-s RMS rises above this × the noise floor
    aic_before_s: float = 5.0    # AIC window around that onset
    aic_after_s: float = 3.0
    edge_s: float = 2.0
    s_search_from: float = 0.4   # S searched from P + this fraction of (largest horizontal amplitude - P)
    min_sp_s: float = 1.0        # S - P limits (s): about 8 km to 1200 km for crustal phases
    max_sp_s: float = 150.0


@dataclass
class Picks:
    p: float | None
    s: float | None
    p_snr: float = np.nan        # STA/LTA peak at the P trigger
    s_ratio: float = np.nan      # horizontal RMS after S / before S
    note: str = ""

    @property
    def quality(self) -> str:
        if self.p is None:
            return "no P"
        good_p = self.p_snr >= 5
        good_s = self.s is not None and self.s_ratio >= 2
        return "good" if good_p and good_s else "fair" if (good_p or good_s) else "poor"

    @property
    def distance_km(self) -> float:
        """Rough epicentral distance from S - P (local/regional crust: about 8 km per second of S - P)."""
        return np.nan if self.p is None or self.s is None else 8.0 * (self.s - self.p)


def _band(x, fs, lo, hi):
    hi = min(hi, 0.45 * fs)
    sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    x = np.asarray(x, float)
    x = x - x.mean()
    # causal filter: a zero-phase (forward-backward) filter spreads energy ahead of a sharp onset and so
    # biases P and S picks early (by ~2 s for a clean 1-Hz-high-passed onset)
    return sosfilt(sos, x * tukey(len(x), 0.02))


def sta_lta(x2, fs, sta_s, lta_s):
    """Classic STA/LTA of an energy series x2 (trailing windows). Ratio at sample i uses samples up to i."""
    ns, nl = max(1, int(sta_s * fs)), max(2, int(lta_s * fs))
    c = np.concatenate([[0.0], np.cumsum(x2)])
    i = np.arange(len(x2))
    sta = (c[i + 1] - c[np.maximum(i + 1 - ns, 0)]) / ns
    lta = (c[np.maximum(i + 1 - ns, 0)] - c[np.maximum(i + 1 - ns - nl, 0)]) / nl
    r = np.zeros_like(sta)
    ok = (i >= ns + nl) & (lta > 0)
    r[ok] = sta[ok] / lta[ok]
    return r


def aic(x):
    """Maeda (1985) AIC on a waveform: minimum = best split between noise and signal."""
    x = np.asarray(x, float)
    n = len(x)
    k = np.arange(1, n - 1)
    c1 = np.cumsum(x ** 2)
    c2 = np.cumsum((x ** 2)[::-1])[::-1]
    m1 = (c1[k - 1] - np.cumsum(x)[k - 1] ** 2 / k) / k                     # variance of x[:k]
    s_tail = np.cumsum(x[::-1])[::-1]
    m2 = (c2[k] - s_tail[k] ** 2 / (n - k)) / (n - k)                       # variance of x[k:]
    with np.errstate(divide="ignore"):
        a = k * np.log(np.maximum(m1, 1e-30)) + (n - k - 1) * np.log(np.maximum(m2, 1e-30))
    out = np.full(n, np.inf)
    out[1:n - 1] = a
    return out


def pick_ps(data: dict, fs: float, cfg: PickConfig | None = None) -> Picks:
    """Automatic P and S picks (seconds from the record start) for one record {E, N, Z}."""
    cfg = cfg or PickConfig()
    n = len(data["Z"])
    edge = int(cfg.edge_s * fs)
    z = _band(data["Z"], fs, cfg.f_low, cfg.f_high)
    e = _band(data["E"], fs, cfg.f_low, cfg.f_high)
    nn = _band(data["N"], fs, cfg.f_low, cfg.f_high)

    # ---- P: STA/LTA on Z (strongest trigger's first crossing), then AIC around it
    r = sta_lta(z ** 2, fs, cfg.sta_s, cfg.lta_s)
    r[:edge] = r[n - edge:] = 0
    if r.max() < cfg.trigger:
        return Picks(None, None, float(r.max()), note=f"no P trigger (max STA/LTA {r.max():.1f} < {cfg.trigger:g})")
    # Walk back from the strongest arrival through the continuous signal until the 2-s RMS envelope drops
    # to near the noise floor: the first P (often weak, e.g. Pn) is where the event's signal begins.
    # Isolated noise bursts earlier in the record are separated from the event by quiet, so they are skipped.
    k_max = int(np.argmax(r))
    w2 = max(1, int(2 * fs))
    env = np.sqrt(np.convolve(z ** 2, np.ones(w2) / w2, mode="same"))
    pre = env[edge:max(edge + 1, k_max)]
    noise = np.percentile(pre, 20) if len(pre) > w2 else np.median(env[edge:n - edge])
    quiet = np.flatnonzero(env[edge:k_max] < cfg.noise_factor * noise)
    k_on = edge + int(quiet[-1]) + 1 if len(quiet) else k_max
    a0 = max(edge, k_on - int(cfg.aic_before_s * fs))
    a1 = min(n - edge, k_on + int(cfg.aic_after_s * fs))
    kp = a0 + int(np.argmin(aic(z[a0:a1])))
    p_t = kp / fs
    p_snr = float(r.max())

    # ---- S: AIC on the horizontals between P and the largest horizontal amplitude after P
    h2 = e ** 2 + nn ** 2
    smooth = max(1, int(0.5 * fs))
    env = np.convolve(h2, np.ones(smooth) / smooth, mode="same")
    s0 = kp + int(cfg.min_sp_s * fs)
    s_end = min(n - edge, kp + int(cfg.max_sp_s * fs))
    if s_end - s0 < int(2 * fs):
        return Picks(p_t, None, p_snr, note="record ends too soon after P for an S pick")
    k_hmax = s0 + int(np.argmax(env[s0:s_end]))
    # search only the later part of the P-to-peak interval: the P coda right after P is not S
    s0 = max(s0, kp + int(cfg.s_search_from * (k_hmax - kp)))
    b1 = min(s_end, k_hmax + int(2 * fs))
    if b1 - s0 < int(2 * fs):
        return Picks(p_t, None, p_snr, note="no S window")
    ae = aic(e[s0:b1])
    an = aic(nn[s0:b1])
    ks = s0 + int(np.argmin(ae + an))
    s_t = ks / fs
    w = int(2 * fs)
    pre = np.sqrt(np.mean(h2[max(kp, ks - w):ks])) if ks - kp > 2 else np.nan
    post = np.sqrt(np.mean(h2[ks:ks + w]))
    ratio = float(post / pre) if pre and np.isfinite(pre) and pre > 0 else np.nan
    return Picks(p_t, s_t, p_snr, ratio)


# ---------------------------------------------------------------- theoretical times from a catalogue event
def theoretical_ps(record_t0: str, origin: str, ev_lat: float, ev_lon: float, depth_km: float,
                   sta_lat: float, sta_lon: float, model: str = "iasp91") -> dict:
    """First P and first S (s from the record start) for an event, with ObsPy TauP (works offline)."""
    from obspy import UTCDateTime
    from obspy.geodetics import gps2dist_azimuth, kilometer2degrees
    from obspy.taup import TauPyModel

    dist_km = gps2dist_azimuth(ev_lat, ev_lon, sta_lat, sta_lon)[0] / 1000.0
    arr = TauPyModel(model).get_travel_times(source_depth_in_km=max(depth_km, 0.0),
                                              distance_in_degree=kilometer2degrees(dist_km),
                                              phase_list=["p", "P", "Pn", "Pg", "s", "S", "Sn", "Sg"])
    tp = min((a.time for a in arr if a.name.upper().startswith("P")), default=np.nan)
    ts = min((a.time for a in arr if a.name.upper().startswith("S")), default=np.nan)
    shift = UTCDateTime(origin) - UTCDateTime(record_t0)
    return dict(P=shift + tp, S=shift + ts, dist_km=dist_km)


def origin_is_rounded(origin: str) -> bool:
    """True when an origin time has no seconds. NIED K-NET/KiK-net file headers give the origin time to the whole
    minute, so iasp91 arrival times computed from it can be off by up to about 30 s."""
    from obspy import UTCDateTime
    try:
        o = UTCDateTime(origin)
    except Exception:  # noqa: BLE001
        return False
    return o.second == 0 and o.microsecond == 0


def record_arrivals(rec, use_header: bool = True, use_auto: bool = True):
    """P and S times (s from the record start) of a record with event metadata in rec.meta (K-NET/KiK-net header:
    origin, ev_lat, ev_lon, ev_depth_km, sta_lat, sta_lon). Returns (P, S, how, note).

    Header origin with seconds: iasp91 P and S when both fall inside the record.
    Header origin rounded to the minute (NIED files): P is picked on the record (pick_ps) and S = P + the iasp91
    S - P time, which does not depend on the origin time; plain iasp91 times only when no P can be picked.
    Otherwise automatic P and S picks. `note` says why plain iasp91 times were not used ('' when they were)."""
    m = rec.meta
    need = ("origin", "ev_lat", "ev_lon", "ev_depth_km", "sta_lat", "sta_lon")
    note, t, rounded = "no event in header", None, False
    if use_header and all(k in m for k in need):
        t = theoretical_ps(rec.t0, m["origin"], m["ev_lat"], m["ev_lon"], m["ev_depth_km"], m["sta_lat"], m["sta_lon"])
        inside = bool(np.isfinite(t["P"]) and np.isfinite(t["S"]) and 0 < t["P"] < t["S"] < rec.duration)
        rounded = origin_is_rounded(m["origin"])
        if rounded:
            note = "header origin rounded to the minute"
        elif inside:
            return float(t["P"]), float(t["S"]), "iasp91", ""
        else:
            note = ("P predicted before the record starts" if np.isfinite(t["P"]) and t["P"] <= 0 else
                    "P/S predicted after the record ends" if np.isfinite(t["S"]) else "iasp91 failed")
    pk = pick_ps(rec.data, rec.fs)
    if rounded:
        sp = float(t["S"] - t["P"]) if np.isfinite(t["S"] - t["P"]) else None
        if pk.p is not None and sp is not None and pk.p + sp < rec.duration:
            return float(pk.p), float(pk.p + sp), f"auto P ({pk.quality}) + iasp91 S-P", note
    if use_auto and pk.p is not None and pk.s is not None:
        return float(pk.p), float(pk.s), f"auto ({pk.quality})", note
    if rounded and np.isfinite(t["P"]) and 0 < t["P"] < t["S"] < rec.duration:
        return float(t["P"]), float(t["S"]), "iasp91 (rounded origin)", note
    return None, None, "no P/S", note


def find_events(record_t0: str, duration_s: float, sta_lat: float, sta_lon: float, min_mag: float = 3.5,
                max_radius_deg: float = 20.0, provider: str = "USGS") -> list[dict]:
    """Catalogue events whose first P would arrive inside the record (needs internet). Newest-arrival first."""
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client

    t0 = UTCDateTime(record_t0)
    cat = Client(provider).get_events(starttime=t0 - 30 * 60, endtime=t0 + duration_s, minmagnitude=min_mag,
                                      latitude=sta_lat, longitude=sta_lon, maxradius=max_radius_deg)
    out = []
    for ev in cat:
        o = ev.preferred_origin() or ev.origins[0]
        m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        depth = (o.depth or 10000.0) / 1000.0
        tt = theoretical_ps(record_t0, str(o.time), o.latitude, o.longitude, depth, sta_lat, sta_lon)
        if not (0 <= tt["P"] <= duration_s):
            continue
        desc = ev.event_descriptions[0].text if ev.event_descriptions else ""
        out.append(dict(origin=str(o.time)[:19], lat=o.latitude, lon=o.longitude, depth_km=round(depth, 1),
                        mag=m.mag if m else np.nan, region=desc, **tt))
    return sorted(out, key=lambda d: -d["mag"] if np.isfinite(d["mag"]) else 0)
