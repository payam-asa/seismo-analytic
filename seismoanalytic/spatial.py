"""Spatial statistics of the site frequency f0 from HVSR at several stations over an area, weighted by the area of
each station's Voronoi cell (after Cheng, Hallal, Vantassel & Cox 2021, J. Geotech. Geoenviron. Eng. 147(8)).

Two cases, as in that paper: each station contributes only its f0 (deterministic), or its lognormal f0 mean and
standard deviation (statistical). The area-weighted lognormal statistics are those of the mixture
    ln f0 ~ sum_i w_i N(mu_i, s_i^2):  mean = sum w_i mu_i,  var = sum w_i (s_i^2 + (mu_i - mean)^2),
with s_i = 0 in the deterministic case. Cell areas are measured by assigning a dense set of points inside the
boundary (convex hull of the stations, enlarged by a buffer) to the nearest station.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, cKDTree

R_EARTH_KM = 6371.0


def local_xy_km(lat, lon):
    """Equirectangular projection to km about the mean position (fine for areas up to a few hundred km)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lat0 = np.deg2rad(lat.mean())
    x = np.deg2rad(lon - lon.mean()) * np.cos(lat0) * R_EARTH_KM
    y = np.deg2rad(lat - lat.mean()) * R_EARTH_KM
    return np.column_stack([x, y])


def boundary_points(xy: np.ndarray, buffer: float = 0.1) -> np.ndarray:
    """Polygon (closed vertex list) of the area: convex hull of the stations enlarged by `buffer` (fraction of the
    site size) away from the centroid; for 2 or collinear stations a rectangle around them."""
    xy = np.asarray(xy, float)
    size = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1e-9)
    c = xy.mean(axis=0)
    try:
        if len(xy) < 3:
            raise ValueError
        hull = xy[ConvexHull(xy).vertices]
        return c + (hull - c) * (1 + buffer)
    except Exception:  # noqa: BLE001  (2 stations or collinear: rectangle)
        pad = max(buffer, 0.1) * size
        (x0, y0), (x1, y1) = xy.min(axis=0) - pad, xy.max(axis=0) + pad
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def voronoi_weights(xy: np.ndarray, buffer: float = 0.1, n_points: int = 40000, seed: int = 0):
    """Area weight of each station's Voronoi cell inside the boundary. Returns (weights, sample points, owner index
    of each point, boundary polygon)."""
    xy = np.asarray(xy, float)
    poly = boundary_points(xy, buffer)
    tri = Delaunay(poly)
    rng = np.random.default_rng(seed)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    pts = lo + rng.random((int(n_points * 1.6), 2)) * (hi - lo)
    pts = pts[tri.find_simplex(pts) >= 0][:n_points]
    owner = cKDTree(xy).query(pts)[1]
    w = np.bincount(owner, minlength=len(xy)) / len(pts)
    return w, pts, owner, poly


def spatial_f0(mu_ln, sigma_ln, weights, statistical: bool = True) -> dict:
    """Area-weighted lognormal f0 statistics. mu_ln, sigma_ln: per-station mean and standard deviation of ln f0;
    statistical=False ignores sigma_ln (deterministic case)."""
    mu = np.asarray(mu_ln, float)
    s = np.nan_to_num(np.asarray(sigma_ln, float)) if statistical else np.zeros(len(mu))
    w = np.asarray(weights, float)
    ok = np.isfinite(mu) & (w > 0)
    w = w[ok] / w[ok].sum()
    m = float(np.sum(w * mu[ok]))
    var = float(np.sum(w * (s[ok] ** 2 + (mu[ok] - m) ** 2)))
    sd = float(np.sqrt(var))
    return dict(f0_Hz=float(np.exp(m)), sigma_ln=sd, f0_lo_Hz=float(np.exp(m - sd)), f0_hi_Hz=float(np.exp(m + sd)),
                T0_s=float(np.exp(-m)), n_stations=int(ok.sum()))


def voronoi_raster(xy: np.ndarray, poly: np.ndarray, n: int = 300):
    """Nearest-station index on an n×n grid over the boundary's bounding box (-1 outside the boundary), for maps."""
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    gx, gy = np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n)
    X, Y = np.meshgrid(gx, gy)
    p = np.column_stack([X.ravel(), Y.ravel()])
    owner = cKDTree(np.asarray(xy, float)).query(p)[1]
    owner[Delaunay(poly).find_simplex(p) < 0] = -1
    return gx, gy, owner.reshape(n, n)
