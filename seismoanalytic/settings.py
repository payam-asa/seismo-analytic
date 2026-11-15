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
    "h_smax", "h_sfilt", "h_sblo", "h_sbhi", "show_pw", "h_slen", "h_snr", "h_ppad",
    "pick_src", "az_step", "az_view", "sp_kind", "sp_buf",
    "df_win", "df_ovl", "df_b", "df_trans", "df_at", "df_sta", "df_lta", "df_smin", "df_smax", "df_fmin", "df_fmax", "df_pmin", "df_pmax", "df_vs",
    "inv_group", "inv_z", "inv_nrand", "inv_fmin", "inv_fmax", "inv_pw", "inv_sf", "inv_ds", "inv_dh", "inv_acc",
    "inv_inc", "inv_seed",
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
