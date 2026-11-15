"""Reading 3-component records: MiniSEED, SAC, GCF and the other ObsPy formats; IRIS TSPAIR; SESAME ASCII (SAF);
PEER strong-motion files (.AT2); plain-text columns.

Every reader returns `Record` objects: E, N, Z arrays of equal length with the same start, plus the sample rate.
"""
from __future__ import annotations

import io as _io
import re
from dataclasses import dataclass, field

import numpy as np

COMP_ALIASES = {"E": "E", "1": "E", "X": "E", "N": "N", "2": "N", "Y": "N", "Z": "Z", "3": "Z", "U": "Z"}


@dataclass
class Record:
    """One 3-component recording, components trimmed to a common start and length."""
    data: dict                      # {"E": ndarray, "N": ndarray, "Z": ndarray}
    fs: float                       # samples per second
    station: str = ""
    prefix: str = ""                # SEED band + instrument code, e.g. "HN", "HH", "EH"
    starttime: str = ""
    source: list = field(default_factory=list)   # file names
    t0: str = ""                    # full UTC start time (ISO), empty for text files without one
    units: str = ""                 # "" = counts (the sidebar calibration applies); else physical units of the data
    position: str = ""              # "surface" / "borehole" for KiK-net (both sensors share the station code)
    meta: dict = field(default_factory=dict)     # event and station header values (K-NET / KiK-net)

    @property
    def n(self) -> int:
        return len(self.data["Z"])

    @property
    def duration(self) -> float:
        return self.n / self.fs

    @property
    def label(self) -> str:
        return f"{self.station} {self.prefix} {self.position} {self.starttime}".replace("  ", " ").strip()


# K-NET / KiK-net (NIED) ASCII files as read by ObsPy: channel NS, EW, UD (K-NET); NS1/EW1/UD1 = KiK-net borehole,
# NS2/EW2/UD2 = KiK-net surface sensor.
NIED_COMP = {"NS": "N", "EW": "E", "UD": "Z"}
NIED_POSITION = {"": "", "1": "borehole", "2": "surface"}


def _nied(channel: str):
    """(component, position) for a K-NET / KiK-net channel name, else None."""
    ch = (channel or "").upper()
    if ch[:2] in NIED_COMP and ch[2:] in NIED_POSITION:
        return NIED_COMP[ch[:2]], NIED_POSITION[ch[2:]]
    return None


def _component(channel: str) -> str | None:
    nied = _nied(channel)
    if nied:
        return nied[0]
    return COMP_ALIASES.get(channel[-1:].upper()) if channel else None


def _nied_meta(stats) -> dict:
    """Event and station values from the header of a K-NET / KiK-net file (times in UTC)."""
    k = getattr(stats, "knet", None) or {}
    out = {key: k.get(src) for key, src in (("ev_lat", "evla"), ("ev_lon", "evlo"), ("ev_depth_km", "evdp"),
                                             ("mag", "mag"), ("sta_lat", "stla"), ("sta_lon", "stlo"),
                                             ("sta_height_m", "stel"))}
    if k.get("evot") is not None:
        out["origin"] = str(k["evot"])
    return {a: b for a, b in out.items() if b is not None}


def records_from_traces(traces, tolerance_s: float = 30.0) -> list[Record]:
    """Group ObsPy traces into 3-component records: same station + instrument, start times within `tolerance_s`."""
    groups: dict = {}
    for tr in sorted(traces, key=lambda t: t.stats.starttime):
        st = tr.stats
        comp = _component(st.channel)
        if comp is None:
            continue
        nied = _nied(st.channel)
        key = (st.station, "HN", nied[1]) if nied else (st.station, st.channel[:2], "")
        placed = False
        for g in groups.setdefault(key, []):
            if comp not in g and abs(st.starttime - next(iter(g.values())).stats.starttime) <= tolerance_s:
                g[comp] = tr
                placed = True
                break
        if not placed:
            groups[key].append({comp: tr})
    out = []
    for (sta, pref, position), glist in groups.items():
        for g in glist:
            if set(g) != {"E", "N", "Z"}:
                continue
            fs = float(g["Z"].stats.sampling_rate)
            if any(abs(float(g[c].stats.sampling_rate) - fs) > 1e-6 for c in "EN"):
                continue
            t0 = max(g[c].stats.starttime for c in "ENZ")
            t1 = min(g[c].stats.endtime for c in "ENZ")
            if t1 <= t0:
                continue
            data = {}
            is_nied = _nied(g["Z"].stats.channel) is not None
            for c in "ENZ":
                tr = g[c].copy().trim(t0, t1, nearest_sample=True)
                x = tr.data.astype(np.float64)
                if is_nied:                      # NIED files: counts × scale factor (ObsPy's calib) = m/s²; the
                    #                                  offset is removed with the mean of the first 10 s (pre-event)
                    x = (x - x[:max(1, int(10 * fs))].mean()) * float(tr.stats.calib)
                data[c] = x
            n = min(len(v) for v in data.values())
            data = {c: v[:n] for c, v in data.items()}
            out.append(Record(data, fs, sta, pref, str(t0)[:19], [getattr(g[c].stats, "_file", "") for c in "ENZ"],
                              str(t0), "m/s²" if is_nied else "", position,
                              _nied_meta(g["Z"].stats) if is_nied else {}))
    return out


def read_obspy_files(files) -> list[Record]:
    """files: list of (name, bytes) or paths. MiniSEED, SAC and anything else ObsPy reads."""
    from obspy import read, Stream
    st = Stream()
    for f in files:
        if isinstance(f, tuple):
            name, raw = f
            s = read(_io.BytesIO(raw))
        else:
            name = str(f)
            s = read(name)
        # join gaps only WITHIN one file; merging across files would join different events of the same channel
        # into one trace spanning the time between them (days -> hundreds of millions of samples)
        s.merge(method=1, fill_value="interpolate")
        for tr in s:
            tr.stats._file = name
        st += s
    return records_from_traces(st)


def read_tspair(text: str):
    """IRIS TSPAIR: header 'TIMESERIES NET_STA_LOC_CHA_Q, N samples, X sps, start, ...' then 'time value' lines.
    Returns (values, fs, channel)."""
    lines = text.splitlines()
    header = lines[0]
    m = re.search(r"([\d.]+)\s*sps", header)
    fs = float(m.group(1)) if m else None
    m2 = re.search(r"TIMESERIES\s+(\S+?),", header)
    code = m2.group(1).split("_") if m2 else []
    vals = [float(p[1]) for p in (ln.split() for ln in lines[1:]) if len(p) >= 2]
    return np.array(vals), fs, (code[1] if len(code) > 1 else ""), (code[3] if len(code) > 3 else "")


def read_text_columns(text: str, fs: float | None = None, order: str = "ENZ") -> Record:
    """Plain text with 3 or 4 columns: [time] E N Z (comma, tab or space separated; '#' comment lines skipped).
    With a time column the sample rate is taken from it; otherwise `fs` is required."""
    rows = []
    for ln in text.splitlines():
        t = ln.strip()
        if not t or t[0] in "#%;":
            continue
        parts = re.split(r"[,\t;\s]+", t)
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            continue                                 # header line
    a = np.array(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] < 3:
        raise ValueError("expected at least 3 numeric columns (E N Z), optionally preceded by time")
    if a.shape[1] >= 4:
        dt = np.median(np.diff(a[:, 0]))
        fs = 1.0 / dt
        cols = a[:, 1:4]
    else:
        if not fs:
            raise ValueError("no time column: give the sample rate")
        cols = a[:, :3]
    data = {c: cols[:, k].copy() for k, c in enumerate(order.upper())}
    return Record(data, float(fs), source=["text"])


# ---------------------------------------------------------------- SESAME ASCII format (SAF)
SAF_COMP = {"V": "Z", "Z": "Z", "U": "Z", "UD": "Z", "UP": "Z", "N": "N", "NS": "N", "E": "E", "EW": "E"}
# unit text -> (factor to SI, SI unit, recorded quantity); unknown units are treated as counts
PHYS_UNITS = {"m/s": (1.0, "m/s", "velocity"), "mm/s": (1e-3, "m/s", "velocity"), "cm/s": (1e-2, "m/s", "velocity"),
              "m/s2": (1.0, "m/s²", "acceleration"), "m/s^2": (1.0, "m/s²", "acceleration"),
              "m/s**2": (1.0, "m/s²", "acceleration"), "cm/s2": (1e-2, "m/s²", "acceleration"),
              "cm/s^2": (1e-2, "m/s²", "acceleration"), "gal": (1e-2, "m/s²", "acceleration"),
              "g": (9.80665, "m/s²", "acceleration")}


def _units(text: str):
    """(factor, SI unit, prefix) for a unit string; (1, "", "HH") for counts / unknown."""
    u = text.strip().lower().replace(" ", "").replace("²", "2")
    if u in PHYS_UNITS:
        f, si, q = PHYS_UNITS[u]
        return f, si, ("HN" if q == "acceleration" else "HH")
    return 1.0, "", "HH"


def read_saf(text: str, name: str = "") -> Record:
    """SESAME ASCII format v1 (Geopsy / SESAME project; Tromino and other noise-survey exports): 'KEY = value'
    header lines (STA_CODE, START_TIME 'yyyy mm dd hh mm ss.sss', SAMP_FREQ, CH0_ID..CH2_ID, optional UNITS),
    a line starting with '####', then one row per sample with the channels in CH0..CH2 order.
    Data in counts (or no UNITS) stay in counts; physical units are converted to SI."""
    head, rows, in_data = {}, [], False
    for ln in text.splitlines():
        t = ln.strip()
        if not t:
            continue
        if in_data:
            rows.append(t.split())
        elif t.startswith("####"):
            in_data = True
        elif "=" in t:
            k, v = t.split("=", 1)
            head[k.strip().upper()] = v.strip()
    if "SAMP_FREQ" not in head or not rows:
        raise ValueError(f"{name}: not a SESAME ASCII (SAF) file (no SAMP_FREQ or no data after '####')")
    a = np.array([[float(x) for x in r[:3]] for r in rows if len(r) >= 3])
    order = [SAF_COMP.get(head.get(f"CH{k}_ID", "VNE"[k]).strip().upper(), None) for k in range(3)]
    if sorted(o for o in order if o) != ["E", "N", "Z"]:
        raise ValueError(f"{name}: SAF channel IDs {order} are not one vertical, one north and one east")
    fac, si, pref = _units(head.get("UNITS", ""))
    data = {c: a[:, k] * fac for k, c in enumerate(order)}
    t0 = ""
    try:
        y, mo, d, h, mi, sec = head.get("START_TIME", "").split()[:6]
        t0 = f"{int(y):04d}-{int(mo):02d}-{int(d):02d}T{int(h):02d}:{int(mi):02d}:{float(sec):06.3f}"
    except ValueError:
        pass
    return Record(data, float(head["SAMP_FREQ"]), head.get("STA_CODE", "SAF"), pref, t0[:19].replace("T", " "),
                  [name], t0, si)


# ---------------------------------------------------------------- PEER strong-motion format (.AT2)
_PEER_VERT = {"UP": 1.0, "V": 1.0, "VER": 1.0, "VERT": 1.0, "Z": 1.0, "UD": 1.0, "DWN": -1.0, "DN": -1.0,
              "DOWN": -1.0}
_PEER_AZ = {"N": 0.0, "NS": 0.0, "E": 90.0, "EW": 90.0, "S": 180.0, "W": 270.0, "L": None, "T": None}


def _peer_component(token: str):
    """('Z', sign) for a vertical, ('H', azimuth deg) for a horizontal, or None."""
    t = token.strip().upper()
    if t in _PEER_VERT:
        return "Z", _PEER_VERT[t]
    m = re.fullmatch(r"([NSEW]?)(\d{1,3})([NSEW]?)", t)
    if m and (m.group(1) or m.group(3)):          # e.g. N45E: azimuth 45 from N towards E
        base = {"N": 0.0, "S": 180.0}.get(m.group(1), 0.0)
        ang = float(m.group(2))
        east = m.group(3) == "E" or m.group(1) == "E"
        return "H", (base + ang if east == (base == 0.0) else base - ang) % 360.0
    if m:
        return "H", float(m.group(2)) % 360.0
    if _PEER_AZ.get(t) is not None:
        return "H", _PEER_AZ[t]
    return None


def read_peer_at2(text: str, name: str = ""):
    """One PEER NGA .AT2 file (acceleration in g, 5 values per line after 'NPTS=..., DT=...'). Returns a dict with
    group key (event + station), station, event, component token, acceleration in m/s², dt."""
    lines = text.splitlines()
    if len(lines) < 5:
        raise ValueError(f"{name}: too short for a PEER file")
    info = lines[1].strip()
    hdr = " ".join(lines[2:4])
    if "UNITS OF G" not in hdr.upper() and "IN G" not in hdr.upper():
        raise ValueError(f"{name}: only PEER acceleration files in units of g (.AT2) are supported")
    m = re.search(r"NPTS\s*=\s*(\d+)\s*,?\s*DT\s*=\s*([\d.Ee+-]+)", hdr, re.I)
    k0 = 4
    if not m:                                     # old layout: "4000  .0100  NPTS, DT"
        m = re.search(r"(\d+)\s+([\d.Ee+-]+)\s+NPTS", lines[3], re.I)
        if not m:
            raise ValueError(f"{name}: no NPTS / DT line found")
    npts, dt = int(m.group(1)), float(m.group(2))
    vals = np.array([float(v) for ln in lines[k0:] for v in ln.replace(",", " ").split()])[:npts]
    parts = [p.strip() for p in info.split(",")]
    comp = parts[-1] if len(parts) > 1 else ""
    if _peer_component(comp) is None:             # fall back to the file name, e.g. ...ELC180.AT2, ...-UP.AT2
        mm = re.search(r"([A-Za-z]*-?)(UP|DWN|DN|\d{3}|[NSEW]\d{1,2}[NSEW])\.AT2$", name, re.I)
        comp = mm.group(2) if mm else comp
    # line 2 is "event[, date], station, component" (NGA-West2: "Imperial Valley-02, 5/19/1940, El Centro Array #9, 180")
    station = parts[-2] if len(parts) >= 3 else (parts[0] if parts else name)
    event = ", ".join(parts[:-2]) if len(parts) >= 3 else ""
    return dict(key=(event, station), event=event, station=station, comp=comp, acc=vals * 9.80665, dt=dt,
                name=name)


def peer_records(items: list) -> tuple[list, list]:
    """Group parsed PEER components (read_peer_at2) into 3-component records. Two horizontals at any azimuths
    (e.g. 180 and 270, or N45E and N45W) are rotated to north and east by solving
    x(a) = N cos a + E sin a for both; a 'DWN' vertical is flipped to positive up.
    Returns (records, notes for files that could not be grouped)."""
    groups, notes, out = {}, [], []
    for it in items:
        groups.setdefault(it["key"], []).append(it)
    for (event, station), g in groups.items():
        vert = [(it, _peer_component(it["comp"])) for it in g]
        z = [(it, c[1]) for it, c in vert if c and c[0] == "Z"]
        h = [(it, c[1]) for it, c in vert if c and c[0] == "H"]
        if len(z) != 1 or len(h) != 2 or abs(g[0]["dt"] - g[-1]["dt"]) > 1e-9:
            notes.append(f"{station} ({event}): need one vertical and two horizontal .AT2 files with the same DT "
                         f"(got components {[it['comp'] for it in g]})")
            continue
        m = min(len(it["acc"]) for it in g)
        (h1, a1), (h2, a2) = h
        A = np.array([[np.cos(np.deg2rad(a1)), np.sin(np.deg2rad(a1))],
                      [np.cos(np.deg2rad(a2)), np.sin(np.deg2rad(a2))]])
        if abs(np.linalg.det(A)) < 0.5:
            notes.append(f"{station} ({event}): horizontal azimuths {a1:g}° and {a2:g}° are not about perpendicular")
            continue
        ne = np.linalg.solve(A, np.vstack([h1["acc"][:m], h2["acc"][:m]]))
        data = {"N": ne[0], "E": ne[1], "Z": z[0][1] * z[0][0]["acc"][:m]}
        out.append(Record(data, 1.0 / g[0]["dt"], station[:40], "HN", event[:40],
                          [it["name"] for it in g], "", "m/s²"))
    return out, notes


def read_any(files, fs_text: float | None = None, notes: list | None = None) -> list[Record]:
    """Dispatch a list of uploaded files (name, bytes) to the right reader. Text files are recognised by content:
    TSPAIR ('TIMESERIES ...'), SAF ('SESAME ASCII ...'), PEER (.AT2 / 'PEER' header), otherwise E N Z columns.
    Reasons why PEER files could not be grouped into 3 components are appended to `notes` when given."""
    text_files, binary = [], []
    for name, raw in files:
        low = name.lower()
        if low.endswith((".txt", ".csv", ".dat", ".asc", ".tspair", ".saf", ".at2")):
            text_files.append((name, raw.decode("utf-8", errors="replace")))
        else:
            binary.append((name, raw))
    recs = read_obspy_files(binary) if binary else []
    is_saf = lambda n, t: t.lstrip()[:40].upper().startswith("SESAME ASCII") or n.lower().endswith(".saf")  # noqa
    is_peer = lambda n, t: n.lower().endswith(".at2") or t.lstrip()[:40].upper().startswith("PEER")  # noqa: E731
    for n, t in text_files:
        if is_saf(n, t):
            recs.append(read_saf(t, n))
    peer = [read_peer_at2(t, n) for n, t in text_files if is_peer(n, t) and not is_saf(n, t)]
    if peer:
        pr, why = peer_records(peer)
        if notes is not None:
            notes.extend(why)
        recs += pr
    other = [(n, t) for n, t in text_files if not (is_saf(n, t) or is_peer(n, t))]
    tsp = [(n, t) for n, t in other if t.lstrip().startswith("TIMESERIES")]
    plain = [(n, t) for n, t in other if not t.lstrip().startswith("TIMESERIES")]
    if tsp:
        comps, fs, sta, pref = {}, None, "", ""
        for n, t in tsp:
            v, fs_, sta, cha = read_tspair(t)
            c = _component(cha)
            if c:
                comps[c], fs, pref = v, fs_, cha[:2]
        if set(comps) == {"E", "N", "Z"} and fs:
            m = min(len(v) for v in comps.values())
            recs.append(Record({c: v[:m] for c, v in comps.items()}, fs, sta, pref, source=[n for n, _ in tsp]))
    for n, t in plain:
        r = read_text_columns(t, fs_text)
        r.source = [n]
        recs.append(r)
    return recs
