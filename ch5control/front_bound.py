"""Necessary condition for a common DEL cap, on the 0.01 degree grid only.

The farm maximum is at least the maximum at its first turbine. In a uniform
downwind model without blockage this rotor has fixed inflow. Minimize its
maximum over all 4,001 yaw and 301 pitch choices. A cap below the resulting
bound by more than 1e-9 is ruled out. A larger cap need not be feasible.
The minimizing pair is a diagnostic, never a farm command.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from py_wake.wind_farm_models.engineering_models import PropagateDownwind

if __package__:
    from .farm import CHANNELS, MODELS, Farm, cases, check_assets
else:
    from farm import CHANNELS, MODELS, Farm, cases, check_assets


def _first_rotor(farm):
    a = np.deg2rad(farm.case.flow_to_deg)
    x, y = (np.asarray(farm.layout[c]) for c in ("x_m", "y_m"))
    streamwise = x * np.cos(a) + y * np.sin(a)
    j = int(np.argmin(streamwise))
    if farm.n < 2 or not np.sort(streamwise)[1] - streamwise[j] > 1e-6:
        raise ValueError(f"{farm.key}: expected one distinct first rotor")
    wake = farm.engine._wake_model(farm.case.ti_percent)
    if not isinstance(wake, PropagateDownwind) or wake.blockage_deficitModel is not None:
        raise ValueError(f"{farm.key}: expected downwind propagation without blockage")
    if wake.site.distance.dw_order_indices(x, y, [farm.wd])[0, 0, 0] != j:
        raise ValueError(f"{farm.key}: inconsistent PyWake turbine order")
    loads = farm.loads
    if loads._lat_ok[j] or loads._dir_ok[j] or loads._greedy_clipped[j]:
        raise ValueError(f"{farm.key}: first rotor has a wake correction or clipping")
    if not np.allclose(
        [loads.ug[j], loads.tig[j]], [farm.case.ws_mps, farm.case.ti_percent], rtol=0, atol=1e-10
    ):
        raise ValueError(f"{farm.key}: first rotor does not receive ambient inflow")
    return j


def _ratios(loads, j, yaw, pitch):
    """Reduce LoadModel.predict at ambient inflow with zero upstream terms."""
    if not (np.array_equal(yaw[:, ::-1], -yaw) and np.array_equal(pitch[:, ::-1], pitch)):
        raise ValueError("Expected mirrored yaw columns at the same pitch")
    u = np.full(yaw.shape, loads.ug[j])
    ti = np.full(yaw.shape, loads.tig[j])
    log_a = loads._network(u, ti, yaw, pitch) - loads._greedy[j]
    original = np.exp(log_a)
    corrected = original.copy()
    sy = np.sin(np.deg2rad(yaw))
    coefs = loads._tower
    corrected[..., 0] = np.exp(
        loads._tb_scale[j]
        * (pitch * coefs[0] + sy * coefs[1] + sy**2 * coefs[2] + sy * loads._orient * coefs[3])
    )
    # Reflected columns give the opposite-yaw network response at fixed pitch.
    even = 0.5 * (log_a[..., 3] + log_a[:, ::-1, 3])
    lines = loads.g[j] * np.exp(
        even[..., None] * loads._line_even + sy[..., None] * loads._line_yaw
    )
    corrected[..., 3] = lines.max(axis=-1) / loads.g[j].max()
    neutral = (yaw == 0) & (pitch == 0)
    for ratios in (original, corrected):
        if not np.all(np.isfinite(ratios) & (ratios > 0)):
            raise ValueError("Invalid first-rotor ratio")
        if not np.allclose(ratios[neutral], 1.0, rtol=0, atol=1e-9):
            raise ValueError("First-rotor Greedy normalization failed")
        ratios[neutral] = 1.0
    return {"A": original, "D": corrected}


def assess(key):
    """Return one lower-bound row per load model after farm and scalar checks."""
    farm = Farm(key)
    j = _first_rotor(farm)
    if (
        CHANNELS != ("TB", "BR", "TT", "FTmax")
        or MODELS != ("A", "D")
        or not np.all(farm.low.reshape(2, -1) == np.array([[-20.0], [0.0]]))
        or not np.all(farm.high.reshape(2, -1) == np.array([[20.0], [3.0]]))
    ):
        raise ValueError("First-rotor bound requires the original model and command domain")

    # Probe the reduction against varying commands at all turbines.
    rng = np.random.default_rng(20261221)
    x = rng.uniform(farm.low, farm.high, (113, 2 * farm.n)).round(2)
    x[:3] = [farm.low, farm.high, farm.zero]
    batch = farm.evaluate(x)
    if not np.allclose(batch["u"][:, j], farm.case.ws_mps, rtol=0, atol=1e-10) or not np.allclose(
        batch["ti"][:, j], farm.case.ti_percent, rtol=0, atol=1e-10
    ):
        raise RuntimeError(f"{key}: controls changed first-rotor inflow")
    probe = _ratios(
        farm.loads, j, np.c_[x[:, j], -x[:, j]], np.repeat(x[:, [j + farm.n]], 2, axis=1)
    )
    delta = np.max([np.max(abs(batch[m]["ratios"][:, j] - probe[m][:, 0])) for m in MODELS])
    if not delta < 1e-9:
        raise RuntimeError(f"{key}: reduced first-rotor response disagrees with farm by {delta}")

    yaw = np.arange(-2000, 2001) / 100
    pitch = np.arange(301) / 100
    minima = {m: np.inf for m in MODELS}
    structural = minima.copy()
    details = {}
    for start in range(0, pitch.size, 6):
        y, p = np.meshgrid(yaw, pitch[start : start + 6])
        for m, ratios in _ratios(farm.loads, j, y, p).items():
            structural[m] = min(structural[m], float(ratios[..., :3].max(axis=-1).min()))
            peak = ratios.max(axis=-1)
            loc = np.unravel_index(peak.argmin(), peak.shape)
            if peak[loc] < minima[m]:
                minima[m] = float(peak[loc])
                details[m] = float(y[loc]), float(p[loc]), ratios[loc].copy()

    rows = []
    digest = check_assets()
    for m in MODELS:
        y, p, values = details[m]
        command = farm.zero.copy()
        command[j], command[j + farm.n] = y, p
        replay = farm.evaluate(command, scalar=True)
        err = np.max(abs(replay[m]["ratios"][0, j] - values))
        if not err < 1e-9:
            raise RuntimeError(f"{key} {m}: first-rotor scalar replay error {err}")
        rows.append(
            dict(
                case=key,
                turbine=j + 1,
                model=m,
                pairs=yaw.size * pitch.size,
                lower_bound=minima[m],
                structural_lower_bound=structural[m],
                yaw_deg=y,
                pitch_offset_deg=p,
                **dict(zip(CHANNELS, values)),
                probe_max_difference=delta,
                scalar_max_difference=err,
                precision_deg=0.01,
                assets_sha256=digest,
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New CSV file")
    parser.add_argument("--cases", nargs="+", choices=list(cases()), default=list(cases()))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or len(args.cases) != len(set(args.cases)):
        parser.error("Provide a positive worker count and distinct case IDs")
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    workers = min(args.workers, len(args.cases))
    if workers == 1:
        results = [assess(k) for k in args.cases]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(assess, args.cases))
    frame = pd.DataFrame([row for group in results for row in group])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, mode="x", index=False)
    print(frame[["case", "turbine", "model", "lower_bound"]].to_string(index=False))


if __name__ == "__main__":
    main()
