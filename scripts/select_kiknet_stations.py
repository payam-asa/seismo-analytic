"""Choose the KiK-net stations for the borehole validation from the Zhu et al. (2020) site database.

Rule (seismoanalytic.kiknet.select_kiknet_stations): KiK-net sites with a logged Vs30, no Vs inversion in the
PS-logging profile, a borehole at least 100 m deep, one significant earthquake H/V peak (Zhu et al.) between 0.8
and 12 Hz with amplitude >= 3, and at least 50 recordings; per NEHRP class (from the logged Vs30), the stations with
the most recordings.

Download the database yourself (it is not part of this repository):
    Zhu, C., Weatherill, G., Cotton, F., Pilz, M., Kwak, D. Y., Kawase, H. (2020). An open-source site database of
    strong-motion stations in Japan: K-NET and KiK-net. V. v1.0.0. GFZ Data Services.
    https://doi.org/10.5880/GFZ.2.1.2020.006 (CC BY 4.0)

    python scripts/select_kiknet_stations.py --db ~/kik_data/Site_Database_v1.0.0.xlsx --out ~/kik_data

Independent test set (none of the stations used to tune the method):
    python scripts/select_kiknet_stations.py --db ~/kik_data/site_db.xlsx --out ~/kik_test \
        --per-class 6 --exclude ~/kik_data/stations.csv

Writes OUT/stations.csv (station, ps_file, borehole_depth_m; the input of validate_kiknet.py, with ps_file left
empty so the script finds the profile in each station's folder) and OUT/selected_stations.csv (the selection with
the logged Vs30, NEHRP class and Zhu et al.'s f0 and A0).
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from seismoanalytic.kiknet import read_zhu_site_database, select_kiknet_stations  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True, help="the site database .xlsx of Zhu et al. (2020)")
    ap.add_argument("--out", required=True, help="folder for stations.csv and selected_stations.csv")
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--min-recordings", type=int, default=50)
    ap.add_argument("--min-borehole", type=float, default=100.0)
    ap.add_argument("--min-a0", type=float, default=3.0)
    ap.add_argument("--exclude", default=None,
                    help="stations to leave out: a CSV with a 'station' column (e.g. the stations.csv of an earlier "
                         "selection) or a comma-separated list; for an independent test set")
    ap.add_argument("--f0-range", type=float, nargs=2, default=(0.8, 12.0), metavar=("FMIN", "FMAX"))
    a = ap.parse_args()
    db = read_zhu_site_database(a.db)
    if a.exclude:
        ex = (set(pd.read_csv(os.path.expanduser(a.exclude))["station"].astype(str)) if a.exclude.endswith(".csv")
              else {x.strip() for x in a.exclude.split(",") if x.strip()})
        db = db[~db["station"].astype(str).isin(ex)]
        print(f"left out {len(ex)} station(s) of the earlier selection")
    sel = select_kiknet_stations(db, a.per_class, a.min_recordings, a.min_borehole, tuple(a.f0_range), a.min_a0)
    os.makedirs(a.out, exist_ok=True)
    st = sel[["station"]].assign(ps_file="", borehole_depth_m=sel["borehole_depth_m"].round().astype(int))
    st.to_csv(os.path.join(a.out, "stations.csv"), index=False)
    cols = ["station", "nehrp_log", "vs30_log", "borehole_depth_m", "f0_zhu_Hz", "A0_zhu", "n_recordings",
            "prefecture", "site_name", "latitude", "longitude"]
    sel[cols].to_csv(os.path.join(a.out, "selected_stations.csv"), index=False)
    print(sel[cols[:7]].to_string(index=False))
    print(f"\n{len(sel)} stations -> {os.path.join(a.out, 'stations.csv')}")


if __name__ == "__main__":
    main()
