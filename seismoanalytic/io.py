"""Reading 3-component records: MiniSEED / SAC (via ObsPy), IRIS TSPAIR and plain-text columns.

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

    @property
    def n(self) -> int:
        return len(self.data["Z"])

    @property
    def duration(self) -> float:
        return self.n / self.fs

    @property
    def label(self) -> str:
        return f"{self.station} {self.prefix} {self.starttime}".strip()


def _component(channel: str) -> str | None:
    return COMP_ALIASES.get(channel[-1:].upper()) if channel else None


def records_from_traces(traces, tolerance_s: float = 30.0) -> list[Record]:
    """Group ObsPy traces into 3-component records: same station + instrument, start times within `tolerance_s`."""
    groups: dict = {}
    for tr in sorted(traces, key=lambda t: t.stats.starttime):
        st = tr.stats
        comp = _component(st.channel)
        if comp is None:
            continue
        key = (st.station, st.channel[:2])
        placed = False
        for g in groups.setdefault(key, []):
            if comp not in g and abs(st.starttime - next(iter(g.values())).stats.starttime) <= tolerance_s:
                g[comp] = tr
                placed = True
                break
        if not placed:
            groups[key].append({comp: tr})
    out = []
    for (sta, pref), glist in groups.items():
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
            for c in "ENZ":
                tr = g[c].copy().trim(t0, t1, nearest_sample=True)
                data[c] = tr.data.astype(np.float64)
            n = min(len(v) for v in data.values())
            data = {c: v[:n] for c, v in data.items()}
            out.append(Record(data, fs, sta, pref, str(t0)[:19], [getattr(g[c].stats, "_file", "") for c in "ENZ"], str(t0)))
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


def read_any(files, fs_text: float | None = None) -> list[Record]:
    """Dispatch a list of uploaded files (name, bytes) to the right reader."""
    text_files, binary = [], []
    for name, raw in files:
        low = name.lower()
        if low.endswith((".txt", ".csv", ".dat", ".asc", ".tspair")):
            text_files.append((name, raw.decode("utf-8", errors="replace")))
        else:
            binary.append((name, raw))
    recs = read_obspy_files(binary) if binary else []
    tsp = [(n, t) for n, t in text_files if t.lstrip().startswith("TIMESERIES")]
    plain = [(n, t) for n, t in text_files if not t.lstrip().startswith("TIMESERIES")]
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
