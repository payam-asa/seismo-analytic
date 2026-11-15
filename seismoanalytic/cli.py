"""Command line: `seismoanalytic app | info | hvsr`.

    seismoanalytic app                                   start the web app (needs: pip install "seismoanalytic[app]")
    seismoanalytic info DATA_FOLDER                      list the 3-component records found
    seismoanalytic hvsr --batch DATA_FOLDER --out results          ambient-noise HVSR of every station
    seismoanalytic hvsr --batch DATA_FOLDER --mode earthquake      earthquake HVSR (P/S from the file header or picked)
    seismoanalytic hvsr --batch KIKNET --mode earthquake --noise-min 5 --p-pad 1   triggered K-NET/KiK-net records
    seismoanalytic hvsr --batch DATA_FOLDER --settings seismoanalytic_settings.json   same settings as in the app

Per station (or per record with --group record) the hvsr command writes <name>_hvsr.csv (mean curve, ±1σ, σ),
<name>.hv (Geopsy layout) and optionally <name>_hvsr.png, plus summary.csv with f0, A0, the per-window f0
statistics and the SESAME checks of all stations, and settings_used.json for reproducibility.
Settings: defaults < --settings file (saved in the app's sidebar) < options given on the command line.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from . import __version__
from .hvsr import H_COMBINE, HVSRConfig, ehvsr_curves, geopsy_hv_text, mhvsr_curves, site_stats
from .io import Record, read_any, read_obspy_files
from .processing import process

SKIP_EXT = (".csv", ".json", ".png", ".jpg", ".pdf", ".md", ".hv", ".xlsx", ".xls", ".zip", ".gz", ".tar", ".py",
            ".ipynb", ".log", ".html", ".docx", ".pptx")
TEXT_EXT = (".txt", ".dat", ".asc")
SPECIAL_TEXT_EXT = (".saf", ".at2", ".tspair")


# ---------------------------------------------------------------- reading
def find_files(inputs: list, include_text: bool = False) -> list[str]:
    out = []
    for p in inputs:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                out += [os.path.join(root, f) for f in sorted(files) if not f.startswith(".")]
        elif os.path.exists(p):
            out.append(p)
        else:
            raise FileNotFoundError(p)
    keep = []
    for f in out:
        low = f.lower()
        if low.endswith(SKIP_EXT) or (low.endswith(TEXT_EXT) and not include_text):
            continue
        keep.append(f)
    return keep


def read_records(files: list[str], fs_text: float | None = None, log=print) -> list[Record]:
    """Records from many files: binary/ObsPy files are checked one by one (unreadable ones are reported and
    skipped) and then grouped into 3-component records across files; text formats go through read_any()."""
    from obspy import read
    binary, text = [], []
    for f in files:
        low = f.lower()
        if low.endswith(SPECIAL_TEXT_EXT + TEXT_EXT + (".csv",)):
            text.append(f)
            continue
        try:
            read(f, headonly=True)
            binary.append(f)
        except Exception as e:  # noqa: BLE001 - any unreadable file is skipped with a note
            log(f"  skipped {f}: {type(e).__name__}")
    recs = read_obspy_files(binary) if binary else []
    if text:
        notes = []
        recs += read_any([(os.path.basename(f), open(f, "rb").read()) for f in text], fs_text, notes)
        for n in notes:
            log(f"  {n}")
    return recs


# ---------------------------------------------------------------- configuration
def build_config(args) -> tuple[HVSRConfig, dict]:
    """HVSRConfig and processing choices: defaults < settings file < command-line options."""
    proc = dict(sens=1.0, detrend=True, band=None, despike=False, mode="noise", s_window_s=None)
    cfg = HVSRConfig()
    if args.settings:
        from .settings import hvsr_options_from_settings
        opt = hvsr_options_from_settings(open(args.settings, encoding="utf-8").read())
        cfg = replace(cfg, **opt["config"])
        proc.update({k: opt[k] for k in ("sens", "detrend", "band", "despike", "mode", "s_window_s")})
    cli = {"noise_win_s": args.window_length, "noise_overlap": args.overlap, "ko_b": args.ko_b,
           "f_min": args.fmin, "f_max": args.fmax, "n_freq": args.nfreq, "h_combine": args.combine,
           "anti_trigger": args.anti_trigger, "sta_s": args.sta, "lta_s": args.lta, "stalta_min": args.stalta_min,
           "stalta_max": args.stalta_max, "transient_max": args.rms_factor, "min_curves": args.min_curves,
           "peak_fmin": args.peak_fmin, "peak_fmax": args.peak_fmax, "snr_min": args.snr,
           "noise_min_s": args.noise_min, "p_pad_s": args.p_pad}
    cfg = replace(cfg, **{k: v for k, v in cli.items() if v is not None})
    if args.combine_first:
        cfg = replace(cfg, combine_before_smoothing=True)
    if args.fft_pad:
        cfg = replace(cfg, fft_pad=True)
    if args.mode:
        proc["mode"] = args.mode
    if args.sensitivity is not None:
        proc["sens"] = args.sensitivity
    if args.no_detrend:
        proc["detrend"] = False
    if args.bandpass:
        proc["band"] = tuple(args.bandpass)
    if args.despike:
        proc["despike"] = True
    if proc["mode"] == "earthquake":
        s_len = args.s_window if args.s_window is not None else (proc["s_window_s"] or 60.0)
        cfg = replace(cfg, eq_windows={"S": float(s_len), "S_coda": None})
    return cfg, proc


# ---------------------------------------------------------------- HVSR of one group of records
def _arrivals(rec: Record, picks: str):
    from .picking import pick_ps, theoretical_ps
    m = rec.meta
    if picks in ("auto-or-header", "header") and all(k in m for k in ("origin", "ev_lat", "ev_lon", "ev_depth_km",
                                                                         "sta_lat", "sta_lon")):
        t = theoretical_ps(rec.t0, m["origin"], m["ev_lat"], m["ev_lon"], m["ev_depth_km"], m["sta_lat"], m["sta_lon"])
        if np.isfinite(t["P"]) and np.isfinite(t["S"]) and 0 < t["P"] < t["S"] < rec.duration:
            return t["P"], t["S"], "header + iasp91"
    if picks == "header":
        return None, None, "no event header"
    pk = pick_ps(rec.data, rec.fs)
    if pk.p is None or pk.s is None:
        return None, None, "automatic picking found no P/S"
    return pk.p, pk.s, f"automatic ({pk.quality})"


def group_hvsr(recs: list, cfg: HVSRConfig, proc: dict, eq_window: str = "S_coda", picks: str = "auto-or-header",
               log=print):
    """(summary, detail, info) for one group of records, or (None, None, info)."""
    calib = 1.0 / proc["sens"] if proc["sens"] else 1.0
    curves, wins, n_rej, notes = [], [], 0, []
    for r in recs:
        data = process(r.data, r.fs, 1.0 if r.units else calib, proc["detrend"], proc["band"], proc["despike"])
        if proc["mode"] == "noise":
            c, nr = mhvsr_curves(data, r.fs, cfg)
            curves += c
            n_rej += nr
        else:
            tp, ts, how = _arrivals(Record(data, r.fs, r.station, meta=r.meta, t0=r.t0), picks)
            if tp is None:
                notes.append(f"{r.label}: {how}")
                continue
            c, info = ehvsr_curves(data, r.fs, tp, ts, cfg)
            if eq_window in c:
                curves.append(c[eq_window])
                wins.append(info.get(f"{eq_window}_win_s", np.nan))
            else:
                notes.append(f"{r.label}: {info.get('note') or info.get(f'{eq_window}_note') or 'no valid band'}")
    info = dict(n_records=len(recs), n_curves=len(curves), n_rejected_windows=n_rej, notes=notes)
    if not curves:
        return None, None, info
    win = cfg.noise_win_s if proc["mode"] == "noise" else float(np.nanmean(wins))
    res = site_stats(curves, win, replace(cfg, min_curves=min(cfg.min_curves, len(curves))))
    if res is None:
        return None, None, info
    return res[0], res[1], info


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "record"


def _plot(path: str, name: str, s: dict, d: dict, cfg: HVSRConfig):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    f = d["freqs"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for c in d["curves"][d["keep"]]:
        ax.plot(f, c, color="0.8", lw=0.6)
    ax.fill_between(f, d["lo"], d["hi"], color="0.6", alpha=0.35, lw=0, label="±1σ")
    ax.plot(f, d["hv"], "k-", lw=2, label=f"{s['curve_dist']} mean")
    if np.isfinite(s["f0_Hz"]):
        ax.axvline(s["f0_Hz"], color="r", ls="--", lw=1, label=f"f0 {s['f0_Hz']:.3f} Hz, A0 {s['A0']:.2f}")
    ax.set_xscale("log")
    ax.set_xlim(cfg.f_min, cfg.f_max)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("H/V")
    ax.set_title(name, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- commands
def cmd_info(args) -> int:
    recs = read_records(find_files(args.inputs, args.include_text), args.fs_text)
    if not recs:
        print("No 3-component record found.")
        return 1
    df = pd.DataFrame([dict(station=r.station, instrument=r.prefix, position=r.position, start=r.starttime,
                            fs_Hz=r.fs, duration_s=round(r.duration, 1), units=r.units or "counts",
                            files=len(set(r.source))) for r in recs])
    print(df.to_string(index=False))
    return 0


def cmd_hvsr(args) -> int:
    inputs = list(args.inputs) + ([args.batch] if args.batch else [])
    if not inputs:
        print("Give data files or a folder (--batch FOLDER).", file=sys.stderr)
        return 2
    cfg, proc = build_config(args)
    log = (lambda *a, **k: None) if args.quiet else print
    files = find_files(inputs, args.include_text)
    log(f"{len(files)} file(s); reading …")
    recs = read_records(files, args.fs_text, log)
    if not recs:
        print("No 3-component record found.", file=sys.stderr)
        return 1
    groups = {}
    for r in recs:
        key = (r.label,) if args.group == "record" else (r.station, r.prefix, r.position)
        groups.setdefault(key, []).append(r)
    os.makedirs(args.out, exist_ok=True)
    method = "MHVSR (ambient noise)" if proc["mode"] == "noise" else f"EHVSR ({args.eq_window})"
    rows = []
    for key, grp in sorted(groups.items()):
        name = _safe("_".join(k for k in key if k))
        s, d, info = group_hvsr(grp, cfg, proc, args.eq_window, args.picks, log)
        row = dict(name=name, station=grp[0].station, instrument=grp[0].prefix, position=grp[0].position,
                   method=method, n_records=info["n_records"], n_curves=info["n_curves"],
                   n_rejected_windows=info["n_rejected_windows"])
        if s is None:
            row["note"] = "; ".join(info["notes"][:3]) or "no usable window/event"
            rows.append(row)
            log(f"{name}: {row['note']}")
            continue
        row.update(n_kept=s["n_kept"], f0_Hz=s["f0_Hz"], A0=s["A0"], T0_s=s["T0_s"],
                   f0_windows_lnmean_Hz=s["f0_curves_lnmean_Hz"], f0_windows_sigma_ln=s["f0_curves_sigma_ln"],
                   f_secondary_Hz=s.get("f_sec_Hz"), sesame_reliable=s["sesame_reliable"],
                   sesame_clear=s["sesame_clear"], reliable=s["reliable"], clear_peak=s["clear_peak"],
                   note="; ".join(info["notes"][:3]))
        rows.append(row)
        sig_col = "sigma_ln" if s["curve_dist"] == "lognormal" else "sigma"
        curve = pd.DataFrame({"freq_Hz": d["freqs"], f"hv_{s['curve_dist']}_mean": d["hv"], "hv_minus_1sd": d["lo"],
                              "hv_plus_1sd": d["hi"], sig_col: d["sigma_ln"], "n_curves": d["n"]})
        with open(os.path.join(args.out, f"{name}_hvsr.csv"), "w", encoding="utf-8") as fh:
            fh.write(f"# seismoanalytic {__version__}; {method}; station {row['station']}; "
                     f"{info['n_curves']} curves ({s['n_kept']} kept) from {info['n_records']} record(s)\n")
            curve.to_csv(fh, index=False)
        with open(os.path.join(args.out, f"{name}.hv"), "w", encoding="utf-8") as fh:
            fh.write(geopsy_hv_text(s, d, f"{name} {method}"))
        if args.plot:
            _plot(os.path.join(args.out, f"{name}_hvsr.png"), f"{name}: {method}", s, d, cfg)
        log(f"{name}: {info['n_curves']} curves, f0 {s['f0_Hz']:.3f} Hz, A0 {s['A0']:.2f}, "
            f"SESAME reliable {s['sesame_reliable']}, clear {s['sesame_clear']}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "summary.csv"), index=False)
    used = {"software": f"seismoanalytic {__version__}", "processing": {k: v for k, v in proc.items()},
            "hvsr_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
            "group": args.group, "eq_window": args.eq_window, "picks": args.picks}
    with open(os.path.join(args.out, "settings_used.json"), "w", encoding="utf-8") as fh:
        json.dump(used, fh, indent=2, default=str)
    log(f"Wrote {len(rows)} result(s) to {args.out}/ (summary.csv, *_hvsr.csv, *.hv"
        + (", *_hvsr.png" if args.plot else "") + ", settings_used.json)")
    return 0


def cmd_app(args) -> int:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print('The web app needs Streamlit and Plotly: pip install "seismoanalytic[app]"', file=sys.stderr)
        return 1
    from .webapp import APP_PATH
    return subprocess.call([sys.executable, "-m", "streamlit", "run", APP_PATH, *args.streamlit_args])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="seismoanalytic", description="Seismo Analytic: HVSR site characterisation "
                                "and ground-motion tools.", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("\n\n", 1)[1].split("Per station")[0])
    p.add_argument("--version", action="version", version=f"seismoanalytic {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("app", help="start the web app in the browser")
    a.add_argument("streamlit_args", nargs="*", help="passed on to streamlit, e.g. --server.port 8502")
    a.set_defaults(func=cmd_app)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("inputs", nargs="*", help="data files and/or folders (searched recursively)")
    common.add_argument("--include-text", action="store_true", help="also read .txt/.dat/.asc column files")
    common.add_argument("--fs-text", type=float, default=None, help="sample rate of text files without time column")

    i = sub.add_parser("info", parents=[common], help="list the 3-component records found in files or folders")
    i.set_defaults(func=cmd_info)

    h = sub.add_parser("hvsr", parents=[common], help="H/V curves, f0 and SESAME checks of many records",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    h.add_argument("--batch", metavar="FOLDER", help="folder with the data (same as giving it as an input)")
    h.add_argument("--out", default="hvsr_results", help="output folder")
    h.add_argument("--mode", choices=("noise", "earthquake"), default=None, help="ambient noise (default) or earthquakes")
    h.add_argument("--settings", metavar="JSON", help="settings file saved in the app (sidebar → Settings file)")
    h.add_argument("--group", choices=("station", "record"), default="station",
                   help="station: pool all records of a station; record: one result per record")
    h.add_argument("--plot", action="store_true", help="also save a PNG per result (needs matplotlib)")
    h.add_argument("--quiet", action="store_true")
    g = h.add_argument_group("processing")
    g.add_argument("--sensitivity", type=float, default=None,
                   help="counts per physical unit (station sheet), e.g. 3000000000; not applied to files in physical units")
    g.add_argument("--no-detrend", action="store_true")
    g.add_argument("--bandpass", type=float, nargs=2, metavar=("LOW", "HIGH"), default=None)
    g.add_argument("--despike", action="store_true")
    g = h.add_argument_group("H/V")
    g.add_argument("--window-length", type=float, default=None, help="noise window length in s (default 100)")
    g.add_argument("--overlap", type=float, default=None, help="noise window overlap 0-0.9 (default 0.5)")
    g.add_argument("--ko-b", type=float, default=None, help="Konno-Ohmachi b (default 20)")
    g.add_argument("--fmin", type=float, default=None)
    g.add_argument("--fmax", type=float, default=None)
    g.add_argument("--nfreq", type=int, default=None)
    g.add_argument("--combine", choices=list(H_COMBINE), default=None, help="horizontal combination (default geometric)")
    g.add_argument("--combine-first", action="store_true", help="combine E, N before smoothing (hvsrpy, Geopsy)")
    g.add_argument("--fft-pad", action="store_true", help="zero-pad FFTs to a power of two ≥ 2^15 (hvsrpy)")
    g.add_argument("--peak-fmin", type=float, default=None)
    g.add_argument("--peak-fmax", type=float, default=None)
    g.add_argument("--min-curves", type=int, default=None)
    g = h.add_argument_group("anti-trigger (ambient noise)")
    g.add_argument("--anti-trigger", choices=("stalta", "rms", "none"), default=None, help="default stalta")
    g.add_argument("--sta", type=float, default=None)
    g.add_argument("--lta", type=float, default=None)
    g.add_argument("--stalta-min", type=float, default=None)
    g.add_argument("--stalta-max", type=float, default=None)
    g.add_argument("--rms-factor", type=float, default=None, help="rms anti-trigger: loudest 1-s RMS / median")
    g = h.add_argument_group("earthquakes")
    g.add_argument("--eq-window", choices=("S", "S_coda"), default="S_coda")
    g.add_argument("--s-window", type=float, default=None, help="length of the S window in s (default 60)")
    g.add_argument("--picks", choices=("auto-or-header", "header", "auto"), default="auto-or-header",
                   help="P/S from the file header (K-NET/KiK-net: event location + iasp91) or picked automatically")
    g.add_argument("--snr", type=float, default=None, help="minimum spectral SNR (default 5)")
    g.add_argument("--noise-min", type=float, default=None,
                   help="minimum pre-P noise in s (default 20; K-NET/KiK-net records: 5)")
    g.add_argument("--p-pad", type=float, default=None,
                   help="pre-P noise ends this many s before P (default 5; K-NET/KiK-net: 1)")
    h.set_defaults(func=cmd_hvsr)
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if argv[:1] == ["app"] and not {"-h", "--help"} & set(argv[1:]):
        # everything after "app" goes to streamlit unchanged, e.g. --server.port 8502 --server.headless true
        return cmd_app(argparse.Namespace(streamlit_args=argv[1:]))
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
