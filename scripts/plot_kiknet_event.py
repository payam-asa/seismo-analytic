"""Plot one KiK-net record from the per-event report (kiknet_events.csv of validate_kiknet.py): the three
components with the P and S times used, the pre-P noise window and the S window, to see why an event was rejected.

    python scripts/plot_kiknet_event.py --events ~/kik_data/results/kiknet_events.csv --data ~/kik_data \
        --station IBRH16 --mag 5.7

Picks the first row matching --station, --position (default surface) and, when given, --mag / --status.
Writes event_<station>_<record>.png next to the events file (NIED data: keep it outside the repository).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from seismoanalytic.io import read_obspy_files  # noqa: E402
from validate_kiknet import EHV_CFG  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", required=True, help="kiknet_events.csv")
    ap.add_argument("--data", required=True, help="the --data folder of validate_kiknet.py")
    ap.add_argument("--station", required=True)
    ap.add_argument("--position", default="surface", choices=("surface", "borehole"))
    ap.add_argument("--mag", type=float, default=None)
    ap.add_argument("--status", default=None, help="e.g. low_snr")
    a = ap.parse_args()
    ev = pd.read_csv(os.path.expanduser(a.events))
    sel = (ev["station"] == a.station) & (ev["position"] == a.position)
    if a.mag is not None:
        sel &= np.isclose(ev["mag"].astype(float), a.mag)
    if a.status:
        sel &= ev["status"] == a.status
    if not sel.any():
        raise SystemExit("no matching row in the events file")
    row = ev[sel].iloc[0]
    names = str(row["files"]).split(";")
    paths = [p for n in names for p in glob.glob(os.path.join(os.path.expanduser(a.data), "**", n), recursive=True)]
    rec = [r for r in read_obspy_files(paths) if r.position == a.position][0]
    t = np.arange(rec.n) / rec.fs
    tp, ts = float(row["tp_s"]), float(row["ts_s"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    for ax, c in zip(axs, "ENZ"):
        ax.plot(t, rec.data[c], "k-", lw=0.5)
        if np.isfinite(tp):
            ax.axvspan(EHV_CFG.edge_s, tp - EHV_CFG.p_pad_s, color="#2471a3", alpha=0.15)
            ax.axvline(tp, color="#2471a3", lw=1)
        if np.isfinite(ts):
            ax.axvspan(ts - EHV_CFG.s_pre_s, rec.duration - EHV_CFG.edge_s, color="#f4c542", alpha=0.2)
            ax.axvline(ts, color="#c0392b", lw=1)
        ax.set_ylabel(f"{c} (m/s²)", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].set_title(f"{a.station} {a.position} {row['record']}  M{row['mag']}  {row['hypo_km']:.0f} km  "
                     f"pick {row['pick']}  status {row['status']}\nblue band = pre-P noise window, "
                     f"blue line = P, red line = S, yellow = S + coda window", fontsize=8)
    axs[-1].set_xlabel("Time from record start (s)", fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.expanduser(a.events)),
                       f"event_{a.station}_{a.position}_{str(row['record']).replace(':', '').replace('-', '')}.png")
    fig.savefig(out, dpi=130)
    print(f"P {tp:.1f} s, S {ts:.1f} s, record {rec.duration:.0f} s -> {out}")


if __name__ == "__main__":
    main()
