"""Frozen Chapter 5 models for one layout and metocean condition.

All speeds use m/s, TI uses percent, headings and offsets use degrees.
No FAST.Farm measurements at the candidate controls are consumed.
"""
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


_DATA = Path(__file__).resolve().parent / "data"
_D = 240.0  # rotor diameter in the paired simulation database


@lru_cache(maxsize=1)
def _load_assets():
    """Load immutable fit parameters and build one shared two-turbine grid."""
    with np.load(_DATA / "frozen.npz", allow_pickle=False) as arrays:
        params = dict(arrays)
    fit = json.loads((_DATA / "fit.json").read_text(encoding="utf-8"))
    flow = json.loads((_DATA / "inflow_fit.json").read_text(encoding="utf-8"))
    expected = {"tower": "absolute_all", "BR": "lateral_direct",
                "YB": "direction_direct", "calibrated": "refitted"}
    if any(fit[k]["name"] != v for k, v in expected.items()):
        raise ValueError("Unexpected Chapter 5 fit")
    weights = np.array([flow[q]["weights"] for q in ("U", "TI")], dtype=float)
    if (weights.shape != (2, 3) or np.any(weights[:, 2] != 0)
            or not np.allclose(weights.sum(axis=1), 1.0)):
        raise ValueError("Expected direct-pair inflow weights")

    with (_DATA / "pairs.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    # Read by column name to permit an asset containing only the required fields.
    def col(k):
        return np.array([r[k] for r in rows], dtype=float)

    coords = np.column_stack([col(k) for k in (
        "WS", "Spacing_D", "Rotation_deg", "Yaw_T1", "Pitch_T1")])
    axes = tuple(np.unique(c) for c in coords.T)
    idx = tuple(np.searchsorted(a, c) for a, c in zip(axes, coords.T))
    sea = np.array([{"Mild": 0, "Normal": 1}[r["WaveCase"]] for r in rows])
    # Each group has a single observation with zero upstream controls.
    _, group = np.unique(col("GroupID"), return_inverse=True)
    neutral = np.flatnonzero((coords[:, 3:] == 0).all(axis=1))
    if (len(rows) != 2324 or len(neutral) != 166
            or not np.all(np.bincount(group[neutral], minlength=group.max()+1) == 1)):
        raise ValueError("Invalid two-turbine neutral references")
    baseline = neutral[np.argsort(group[neutral])][group]
    if (np.any(coords[:, :3] != coords[baseline, :3])
            or np.any(sea != sea[baseline])):
        raise ValueError("Two-turbine group mismatch")
    v = np.column_stack([col(k) for k in (
        "T2_DEL_TowerBase", "T2_DEL_BladeRoot", "T2_DEL_YawBearing",
        "T2_Mean_RotorEffectiveSpeed_mps", "T2_TI_RotorEffective_pct")])
    if not np.all(np.isfinite(v) & (v > 0)):
        raise ValueError("Invalid two-turbine response")
    shape = tuple(len(a) for a in axes)
    table = np.full((2,) + shape + (5,), np.nan)
    table[(sea,) + idx] = np.column_stack((
        np.log(v[:, :3] / v[baseline, :3]), v[:, 3:] - v[baseline, 3:]))
    missing = np.isnan(table[1, ..., 0])
    if np.isnan(table[0]).any() or missing.sum() != 28:
        raise ValueError("Unexpected two-turbine table coverage")
    # Keep both sea anchors for loads. Speed and TI average available seas.
    values = np.concatenate((table[0, ..., :3], np.nan_to_num(table[1, ..., :3]),
                             np.nanmean(table[..., 3:], axis=0), missing[..., None]), axis=-1)
    # Interpolate fixed spatial coordinates once per site. The remaining two
    # dimensions are the upstream yaw grid and the two pitch levels.
    if not np.array_equal(axes[4], [0., 2.]):
        raise ValueError("Expected pitch anchors at zero and two degrees")
    grid = RegularGridInterpolator(axes[:3], values, bounds_error=True)
    return (params, np.asarray(fit["tower"]["coef"]), fit["calibrated"]["coef"],
            weights[:, 1], axes[3], grid)


def _finite(name, values, shape):
    a = np.asarray(values, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return a


class LoadModel:
    """Precompute the Greedy reference and nearest-upstream lookups.

    Turbines must retain the same order in every input. DEL_TB_g is in the
    archived tower-base units (kN m). lines_g has columns F1, F2, F3, each
    a separate mean Greedy DEL. flow_to defines the layout rotation,
    load_heading is the replay network input, and relative_deg is the
    nominal inflow heading relative to the mooring frame.
    """

    def __init__(self, x_m, y_m, flow_to, U0, Hs, load_heading, relative_deg,
                 U_g, TI_g, DEL_TB_g, lines_g):
        self.n = n = np.asarray(x_m).size
        if n == 0:
            raise ValueError("A nonempty layout is required")
        x = _finite("x_m", x_m, (n,))
        y = _finite("y_m", y_m, (n,))
        if np.unique(x + 1j*y).size != n:
            raise ValueError("Turbine positions must be distinct")
        self.ug = _finite("U_g", U_g, (n,)).copy()
        self.tig = _finite("TI_g", TI_g, (n,)).copy()
        tb = _finite("DEL_TB_g", DEL_TB_g, (n,))
        self.g = _finite("lines_g", lines_g, (n, 3)).copy()
        if any(np.any(a <= 0) for a in (self.ug, self.tig, tb, self.g)):
            raise ValueError("Positive Greedy speed, TI, tower and line DELs required")
        flow_to, U0, Hs, load_heading, relative_deg = _finite(
            "Condition and angles", [flow_to, U0, Hs, load_heading, relative_deg], (5,))
        if not (6 <= U0 <= 9 and 2 <= Hs <= 6):
            raise ValueError("U0 must be 6–9 m/s and Hs must be 2–6 m")
        self._p, self._tower, line, self._blend, self._yaw_axis, grid = _load_assets()
        self._hs = (Hs - 2.) / 4.
        angle = load_heading % 120.
        phase = np.pi * min(angle, 120. - angle) / 60.
        self._harmonics = np.cos(phase * np.arange(1, 4))
        self._tb_scale = 60000. / tb
        self._orient = np.sin(3 * np.deg2rad(relative_deg))
        theta = np.deg2rad(relative_deg - np.array([0., 240., 120.]))
        self._line_even = line[0] + line[1] * np.cos(theta)
        self._line_yaw = line[2] * np.sin(theta)
        self._greedy = self._network(self.ug, self.tig, np.zeros(n), np.zeros(n))
        self._greedy_clipped = self._outside(self.ug, self.tig)

        # Match the archived nearest-source rule before limiting the spacing.
        z = (x + 1j*y) * np.exp(-1j*np.deg2rad(flow_to)) / _D
        dr = z[:, None] - z[None, :]
        ok = (dr.real > 0) & (abs(dr.imag) <= dr.real * np.tan(np.deg2rad(15.)) + 1e-8)
        self._source = np.argmin(np.where(ok, abs(dr), np.inf), axis=1)
        r = dr[np.arange(n), self._source]
        supported = ok.any(axis=1) & (abs(r) >= 5.) & (abs(r) <= 12.)
        distance = np.clip(abs(r), 7., 9.)
        direction = np.angle(r)
        lateral = np.arcsin(np.clip(r.imag / distance, -1., 1.))
        lat_ok = abs(lateral) <= np.deg2rad(15.)
        # At a numerical endpoint the original in-domain pair survives.
        raw_ok = (abs(r) >= 7.-1e-8) & (abs(r) <= 9.+1e-8)
        lateral = np.where(lat_ok, lateral, direction)

        def lookup(angles, valid):
            a = np.clip(np.rad2deg(angles), -15., 15.)
            response = grid(np.column_stack((np.full(n, U0), distance, a)))
            # The two missing Normal blocks omit all yaw and pitch levels.
            active = valid & (self._hs * response[:, 0, 0, 8] < 1.e-10)
            wet = (1.-self._hs)*response[..., :3] + self._hs*response[..., 3:6]
            return np.concatenate((wet, response[..., 6:8]), axis=-1), active

        self._lat, self._lat_ok = lookup(lateral, supported & (lat_ok | raw_ok))
        self._dir, self._dir_ok = lookup(direction, supported)
        self._indices = np.arange(n)

    def _outside(self, u, ti):
        lo, hi = self._p["ws"]
        low_ti, high_ti = self._p["ti"]
        return (u < lo) | (u > hi) | (ti < low_ti) | (ti > high_ti)

    def _network(self, u, ti, yaw, pitch):
        """Four log DELs. Skip unused sea anchors and bound activation memory."""
        p = self._p
        z = np.empty(yaw.shape + (8,))
        z[..., 0] = (np.clip(u, *p["ws"]) - 6.5) / 2.5
        z[..., 1] = (np.clip(ti, *p["ti"]) - 11.) / 7.
        z[..., 2:5] = self._harmonics
        z[..., 5] = yaw / 25.
        z[..., 6] = (pitch - 2.) / 2.
        z = z.reshape(-1, 8)
        out = np.zeros((len(z), 4))
        for level, weight in ((-1., 1. - self._hs), (1., self._hs)):
            if weight == 0.:
                continue
            z[:, 7] = level
            for i in range(0, len(z), 4096):
                a = z[i:i+4096]
                for k in range(3):
                    a = a @ p[f"W{k}"]
                    a += p[f"b{k}"]
                    np.tanh(a, out=a)
                val = (a @ p["W3"] + p["b3"]) * p["scale"] + p["center"]
                out[i:i+4096] += weight * val
        return out.reshape(yaw.shape + (4,))

    def _pair(self, yaw, pitch):
        """Interpolate the two fixed tables over the nearest source commands."""
        source_yaw = yaw[:, self._source]
        source_pitch = pitch[:, self._source]
        axis = self._yaw_axis
        j = np.clip(np.searchsorted(axis, source_yaw, side="right") - 1, 0, len(axis)-2)
        f = ((source_yaw - axis[j]) / (axis[j+1] - axis[j]))[..., None]
        t = np.minimum(source_pitch / 2., 1.)[..., None]

        def interp(table):
            def at(k):
                return ((1.-t)*table[self._indices, k, 0] + t*table[self._indices, k, 1])
            return (1.-f)*at(j) + f*at(j+1)

        frac = 2. / np.maximum(2., source_pitch)
        return (interp(self._lat), interp(self._dir), frac*self._lat_ok, frac*self._dir_ok)

    def predict(self, yaw, pitch, U_x, TI_x, model="D"):
        """Evaluate batch x turbine arrays. Return ratios in TB, BR, YB, FT order.

        Ratios of one indicate Greedy. The FT denominator is the largest
        Greedy line mean. 'clipped' marks raw or adjusted network inflows
        outside its training bounds. Model D never drops to a fallback fit.
        """
        yaw = np.asarray(yaw, dtype=float)
        if yaw.ndim != 2 or not yaw.shape[0] or yaw.shape[1] != self.n:
            raise ValueError(f"Expected nonempty arrays with shape (batch, {self.n})")
        yaw = _finite("yaw", yaw, yaw.shape)
        pitch = _finite("pitch", pitch, yaw.shape)
        u = _finite("U_x", U_x, yaw.shape)
        ti = _finite("TI_x", TI_x, yaw.shape)
        if np.any(np.abs(yaw) > 25) or np.any((pitch < 0) | (pitch > 4)):
            raise ValueError("Yaw must be ±25 degrees or less and pitch must be 0–4 degrees")
        if np.any(u <= 0) or np.any(ti <= 0):
            raise ValueError("Positive candidate speed and TI required")
        if model not in ("A", "D"):
            raise ValueError("Select Chapter 5 model A or D")
        clipped = self._outside(u, ti) | self._greedy_clipped
        log_ratio = self._network(u, ti, yaw, pitch) - self._greedy
        lines = None
        if model == "D":
            own = self._network(self.ug, self.tig, yaw, pitch) - self._greedy
            raw_wake = log_ratio - own
            lat, direction, wl, wd = self._pair(yaw, pitch)
            wake = wl[..., None]*lat[..., :3] + (1.-wl[..., None])*raw_wake[..., :3]
            sy = np.sin(np.deg2rad(yaw))
            features = np.stack((pitch, sy, sy**2, sy*self._orient,
                                 wake[..., 0], wake[..., 2]), axis=-1)
            log_ratio[..., 0] = self._tb_scale * (features @ self._tower)
            log_ratio[..., 1] = own[..., 1] + wake[..., 1]
            log_ratio[..., 2] = own[..., 2] + wd*direction[..., 2] + (1.-wd)*raw_wake[..., 2]

            # Only the fairlead model consumes the adjusted inflow.
            u = u + self._blend[0]*wl*(lat[..., 3] - (u - self.ug))
            ti = ti + self._blend[1]*wl*(lat[..., 4] - (ti - self.tig))
            if np.any(u <= 0) or np.any(ti <= 0):
                raise ValueError("Non-positive adjusted inflow")
            clipped |= self._outside(u, ti)
            even = 0.5 * (self._network(u, ti, yaw, pitch)[..., 3]
                          + self._network(u, ti, -yaw, pitch)[..., 3]) - self._greedy[:, 3]
            lines = self.g * np.exp(even[..., None]*self._line_even
                                    + sy[..., None]*self._line_yaw)
        ratios = np.exp(log_ratio)
        if lines is not None:
            ratios[..., 3] = lines.max(axis=-1) / self.g.max(axis=-1)
        if not np.all(np.isfinite(ratios) & (ratios > 0)):
            raise ValueError("Invalid predicted load ratio")
        return {"ratios": ratios, "clipped": clipped, "lines": lines,
                "U_adjusted": u, "TI_adjusted": ti}
