"""Save and load the app settings as JSON, so an analysis can be repeated exactly.

The functions work on any mapping (Streamlit's session state or a plain dict), which keeps them testable.
Record-specific choices (which record is shown, picks, coordinates) are not part of a settings file.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

SETTINGS_KEYS = (
    "source", "fs_text", "demo_f0", "demo_a0", "demo_min", "sens", "detrend", "use_bp", "bp_lo", "bp_hi", "despike",
    "view", "d_fft", "d_ko", "d_konp", "d_ovl", "d_smm", "fhp", "mcomp",
    "gm_fhp", "gm_damp", "gm_tmin", "gm_tmax", "gm_nper", "gm_thr", "gm_cavthr", "gm_si", "gm_asi", "gm_rot",
    "gm_curves", "gm_true", "gm_ylog", "gm_dc",
    "fs_b", "fs_taper", "fs_tapfrac", "fs_ecorr",
    "mode", "hcomb", "hb", "h_fmin", "h_fmax", "h_az", "rot_step", "rot_pp", "f0_dist", "curve_dist", "h_first", "h_pad",
    "h_pfmin", "h_pfmax", "h_amin", "h_mincur", "h_win", "h_ovl", "h_trans", "h_at", "h_sta", "h_lta", "h_smin",
    "h_smax", "h_sfilt", "h_sblo", "h_sbhi", "h_nmin", "show_pw", "h_slen", "h_snr", "h_ppad",
    "pick_src", "az_step", "az_view", "sp_kind", "sp_buf",
    "df_win", "df_ovl", "df_b", "df_trans", "df_at", "df_sta", "df_lta", "df_smin", "df_smax", "df_fmin", "df_fmax", "df_pmin", "df_pmax", "df_vs",
    "inv_group", "inv_z", "inv_nrand", "inv_fmin", "inv_fmax", "inv_pw", "inv_sf", "inv_ds", "inv_dh", "inv_acc",
    "inv_inc", "inv_seed", "inv_method", "inv_sigma",
)
TUPLE_KEYS = ("gm_asi",)            # range sliders: JSON lists back to tuples


def _plain(v):
    """A JSON-safe copy of a widget value, or None if it is not a simple value."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        items = [_plain(x) for x in v]
        return items if all(x is not None for x in items) else None
    return None


def settings_dict(state, version: str, inversion_limits: dict | None = None) -> dict:
    vals = {k: _plain(state[k]) for k in SETTINGS_KEYS if k in state}
    out = {"app": "Seismo Analytic", "version": version,
           "saved": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
           "settings": {k: v for k, v in vals.items() if v is not None}}
    if inversion_limits:
        out["inversion_limits"] = inversion_limits
    return out


def settings_json(state, version: str, inversion_limits: dict | None = None) -> str:
    return json.dumps(settings_dict(state, version, inversion_limits), indent=2, ensure_ascii=False)


def apply_settings(state, data: dict | str | bytes) -> tuple[int, dict | None, str | None]:
    """Write the known settings of a saved file into `state`.

    Returns (number of values set, inversion limits or None, version the file was saved with or None).
    Unknown keys are ignored, so files from older or newer versions load as far as possible.
    """
    if isinstance(data, (str, bytes)):
        data = json.loads(data)
    if not isinstance(data, dict) or not isinstance(data.get("settings"), dict):
        raise ValueError("not a Seismo Analytic settings file")
    n = 0
    for k, v in data["settings"].items():
        if k in SETTINGS_KEYS and v is not None:
            state[k] = tuple(v) if k in TUPLE_KEYS and isinstance(v, list) else v
            n += 1
    lim = data.get("inversion_limits")
    return n, (lim if isinstance(lim, dict) else None), data.get("version")


# app widget key -> HVSRConfig field, for using a settings file saved in the app on the command line
HVSR_FIELDS = {
    "hcomb": "h_combine", "hb": "ko_b", "h_fmin": "f_min", "h_fmax": "f_max", "h_az": "azimuth_deg",
    "rot_step": "rot_step_deg", "rot_pp": "rot_percentile", "f0_dist": "f0_dist", "curve_dist": "curve_dist",
    "h_first": "combine_before_smoothing", "h_pad": "fft_pad", "h_pfmin": "peak_fmin", "h_pfmax": "peak_fmax",
    "h_amin": "peak_amin", "h_mincur": "min_curves", "h_win": "noise_win_s", "h_ovl": "noise_overlap",
    "h_trans": "transient_max", "h_sta": "sta_s", "h_lta": "lta_s", "h_smin": "stalta_min", "h_smax": "stalta_max",
    "h_snr": "snr_min", "h_ppad": "p_pad_s", "h_nmin": "noise_min_s",
}
AT_LABELS = {"STA/LTA": "stalta", "1-s RMS": "rms", "None": "none"}


def hvsr_options_from_settings(data: dict | str | bytes) -> dict:
    """Translate an app settings file into command-line options: HVSRConfig fields plus processing choices.
    Returns dict(config={field: value}, mode "noise"/"earthquake", sens, detrend, band, despike, s_window_s)."""
    if isinstance(data, (str, bytes)):
        data = json.loads(data)
    s = data.get("settings", data)
    cfg = {f: s[k] for k, f in HVSR_FIELDS.items() if k in s}
    if "h_combine" in cfg and cfg["h_combine"] in ("rotdpp", "azimuth"):
        cfg["combine_before_smoothing"] = False
    if "h_at" in s:
        cfg["anti_trigger"] = next((v for k, v in AT_LABELS.items() if str(s["h_at"]).startswith(k)), "stalta")
    if s.get("h_sfilt") and "h_sblo" in s and "h_sbhi" in s:
        cfg["stalta_band"] = (float(s["h_sblo"]), float(s["h_sbhi"]))
    if "min_curves" in cfg:
        cfg["min_curves"] = int(cfg["min_curves"])
    band = (float(s["bp_lo"]), float(s["bp_hi"])) if s.get("use_bp") and "bp_lo" in s and "bp_hi" in s else None
    return dict(config=cfg, mode="earthquake" if str(s.get("mode", "")).startswith("Earthquake") else "noise",
                sens=float(s.get("sens", 1.0)), detrend=bool(s.get("detrend", True)), band=band,
                despike=bool(s.get("despike", False)), s_window_s=s.get("h_slen"))
