"""Readers for SESAME ASCII (SAF) and PEER .AT2 files, through read_any() as the app uses them."""
import numpy as np
import pytest

from seismoanalytic.io import _peer_component, read_any

FS = 100.0
N = 1000
T = np.arange(N) / FS


def _saf(units="", order=("V", "N", "E")):
    v, n, e = np.sin(T), 2 * np.sin(T), 3 * np.sin(T)
    cols = {"V": v, "N": n, "E": e}
    head = ["SESAME ASCII data format (saf) v. 1   (this line must not be modified)", "STA_CODE = TR01",
            "START_TIME = 2024 03 05 10 20 30.500", f"SAMP_FREQ = {FS:g}", f"NDAT = {N}"]
    head += [f"CH{k}_ID = {c}" for k, c in enumerate(order)]
    if units:
        head.append(f"UNITS = {units}")
    head.append("####--------------------------------------------")
    rows = [" ".join(f"{cols[c][i]:.6f}" for c in order) for i in range(N)]
    return ("tr01.saf", "\n".join(head + rows).encode())


def _at2(event, station, comp, values, dt=0.01, name=None):
    lines = ["PEER NGA STRONG MOTION DATABASE RECORD", f"{event}, {station}, {comp}",
             "ACCELERATION TIME SERIES IN UNITS OF G", f"NPTS=  {len(values)}, DT=   {dt:.4f} SEC"]
    lines += ["  ".join(f"{v:.7E}" for v in values[i:i + 5]) for i in range(0, len(values), 5)]
    return (name or f"{station}_{comp}.AT2", "\n".join(lines).encode())


def test_saf_counts_and_channel_order():
    r = read_any([_saf(order=("E", "V", "N"))])[0]
    assert (r.station, r.fs, r.n, r.units) == ("TR01", FS, N, "")          # no UNITS -> counts
    assert np.allclose(r.data["Z"], np.sin(T), atol=1e-6)
    assert np.allclose(r.data["N"], 2 * np.sin(T), atol=1e-6)
    assert np.allclose(r.data["E"], 3 * np.sin(T), atol=1e-6)
    assert r.t0.startswith("2024-03-05T10:20:30")


@pytest.mark.parametrize("units,factor,si,prefix", [("m/s", 1.0, "m/s", "HH"), ("mm/s", 1e-3, "m/s", "HH"),
                                                    ("cm/s2", 1e-2, "m/s²", "HN"), ("g", 9.80665, "m/s²", "HN")])
def test_saf_physical_units(units, factor, si, prefix):
    r = read_any([_saf(units)])[0]
    assert (r.units, r.prefix) == (si, prefix)
    assert np.allclose(r.data["N"], 2 * np.sin(T) * factor, atol=1e-6 * factor)


def test_peer_components():
    assert _peer_component("UP") == ("Z", 1.0) and _peer_component("DWN") == ("Z", -1.0)
    assert _peer_component("180") == ("H", 180.0)
    assert _peer_component("N45E") == ("H", 45.0) and _peer_component("N45W") == ("H", 315.0)
    assert _peer_component("S30E") == ("H", 150.0)


def test_peer_rotation_units_and_grouping():
    north, east, up = np.sin(T), np.cos(T), 0.5 * np.sin(2 * T)
    files = [_at2("Test Quake 2001-01-01", "Station A", "180", -north),     # pointing south
             _at2("Test Quake 2001-01-01", "Station A", "270", -east),      # pointing west
             _at2("Test Quake 2001-01-01", "Station A", "DWN", -up),        # positive down
             _at2("Other Quake 2002-02-02", "Station B", "N45E", (north + east) / np.sqrt(2)),
             _at2("Other Quake 2002-02-02", "Station B", "N45W", (north - east) / np.sqrt(2)),
             _at2("Other Quake 2002-02-02", "Station B", "UP", up)]
    recs = {r.station: r for r in read_any(files)}
    assert set(recs) == {"Station A", "Station B"}
    for r in recs.values():
        assert (r.fs, r.units, r.prefix, len(r.source)) == (100.0, "m/s²", "HN", 3)
        assert np.allclose(r.data["N"], 9.80665 * north, atol=1e-5)
        assert np.allclose(r.data["E"], 9.80665 * east, atol=1e-5)
        assert np.allclose(r.data["Z"], 9.80665 * up, atol=1e-5)


def test_peer_incomplete_group_is_reported():
    notes = []
    recs = read_any([_at2("Q", "Lonely", "000", np.sin(T)), _at2("Q", "Lonely", "090", np.cos(T))], notes=notes)
    assert recs == [] and len(notes) == 1 and "one vertical" in notes[0]


def test_peer_component_from_file_name():
    """Some files carry the component only in the file name (e.g. RSN6_IMPVALL.I_I-ELC180.AT2)."""
    files = [_at2("Imperial Valley", "El Centro", "", np.sin(T), name="RSN6_IMPVALL.I_I-ELC180.AT2"),
             _at2("Imperial Valley", "El Centro", "", np.cos(T), name="RSN6_IMPVALL.I_I-ELC270.AT2"),
             _at2("Imperial Valley", "El Centro", "", np.sin(T), name="RSN6_IMPVALL.I_I-ELC-UP.AT2")]
    # an empty component field leaves 2 comma fields: event, station
    r = read_any(files)
    assert len(r) == 1 and np.allclose(r[0].data["N"], -9.80665 * np.sin(T), atol=1e-5)


def test_peer_nga_west2_header_two_stations_one_event():
    """NGA-West2 line 2 has 4 fields; two stations of the same event must become two records."""
    files = []
    for sta in ("El Centro Array #9", "Brawley Airport"):
        for comp, x in (("180", np.sin(T)), ("270", np.cos(T)), ("UP", np.sin(T))):
            files.append(_at2("Imperial Valley-02, 5/19/1940", sta, comp, x, name=f"{sta[:4]}{comp}.AT2"))
    recs = read_any(files)
    assert sorted(r.station for r in recs) == ["Brawley Airport", "El Centro Array #9"]
    assert all(r.starttime == "Imperial Valley-02, 5/19/1940" for r in recs)
