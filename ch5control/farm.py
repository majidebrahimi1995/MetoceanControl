"""Chapter 5 objective and constraints for the two large layouts.

The turbine order is the original chapter4/farms.json order, numbered from 1.
No candidate FAST.Farm outputs, policy, training, or live controller are used.
"""
from pathlib import Path
import sys
import hashlib
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'chapter4'))
from pmax.optimize import FarmPower
from selected_pywake import SelectedPyWake
from joint_pywake import c
if __package__:
    from .model import LoadModel
else:
    from model import LoadModel

CHANNELS = ('TB', 'BR', 'TT', 'FTmax')
MODELS = ('A', 'D')


def check_assets():
    """Detect edited tables, weights, cases, or mismatched turbine references."""
    manifest = HERE / 'assets.sha256'
    for record in manifest.read_text(encoding="utf-8").splitlines():
        sha, path = record.split('  ', 1)
        file = ROOT / path
        raw = file.read_bytes()
        if file.suffix in ('.csv','.json'):
            raw = raw.replace(b'\r\n',b'\n').replace(b'\r',b'\n')
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f'Chapter 5 asset mismatch in {path}')
    return hashlib.sha256(manifest.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def cases():
    df = pd.read_csv(ROOT / 'chapter4/pmax/cases.csv')
    if not df.case.is_unique:
        raise ValueError('Duplicate case IDs')
    return {entry['case']: SimpleNamespace(**entry) for entry in df.to_dict('records')}


def by_turbine(path, key, n):
    frame = pd.read_csv(path, float_precision='round_trip')
    frame = frame.loc[frame.case == key].sort_values('turbine').reset_index(drop=True)
    if not np.array_equal(frame.turbine, np.arange(1, n+1)) or frame.isna().any().any():
        raise ValueError(f'{path.name} requires exactly {n} complete turbines for {key}')
    return frame


def match(a, b, label, atol=3e-8):
    np.testing.assert_allclose(a, b, rtol=0., atol=atol, err_msg=label)


class Farm(FarmPower):
    def __init__(self, key, engine=None):
        check_assets()
        super().__init__(engine if engine is not None else SelectedPyWake(run=None), cases()[key])
        self.key = key
        n = self.n
        self.low = np.r_[np.full(n, -20.), np.zeros(n)]
        self.high = np.r_[np.full(n, 20.), np.full(n, 3.)]
        self.zero = np.zeros(2*n)
        g = by_turbine(HERE / 'data/greedy.csv', key, n)
        self.g = g
        for field in ('x_m', 'y_m'):
            match(g[field], self.layout[field], f'{key} {field}', 1e-5)
        for field, expected in [('U0', self.case.ws_mps), ('TI0', self.case.ti_percent),
                                ('flow_to', self.case.flow_to_deg), ('load_heading', self.case.flow_to_deg),
                                ('relative_deg', g.relative_deg[0]), ('Hs', g.Hs[0])]:
            match(g[field], expected, f'{key} {field}', 1e-9)
        self.loads = LoadModel(g.x_m, g.y_m, g.flow_to[0], g.U0[0], g.Hs[0],
                               g.load_heading[0], g.relative_deg[0], g.U_g, g.TI_g,
                               g.DEL_TB_g, g[['F1_g','F2_g','F3_g']].to_numpy())
        self.archive = by_turbine(HERE / 'checks/pmax.csv', key, n)
        self.pmax = np.r_[self.archive.yaw, self.archive.pitch]
        self.refs = self.evaluate(np.stack([self.zero, self.pmax]))
        r = self.refs
        match(r['u'][0], g.U_g, 'Greedy local speed')
        match(r['ti'][0], g.TI_g, 'Greedy local TI')
        match(r['u'][1], self.archive.U_x, 'Pmax local speed')
        match(r['ti'][1], self.archive.TI_x, 'Pmax local TI')
        match(r['pw'][1], self.archive.power_MW, 'Pmax rotor power by turbine')
        if r['clipped'][0]:
            raise ValueError(f'{key}: Greedy is outside the network domain')

    def flow(self, commands):
        """Same calibrated wake model and two tilt iterations as FarmPower.evaluate.

        Return local speeds and TI alongside the power computed in the same pass.
        """
        yaw, pitch = np.split(commands.T, 2, axis=0)
        ws = np.full(yaw.shape[1], self.case.ws_mps)
        model = self.engine._wake_model(self.case.ti_percent)
        guess = np.broadcast_to(ws, yaw.shape)
        for _ in range(self.engine.spec.tilt_iterations):
            tilt = c.compute_tilt(self.engine.composite, guess, pitch, self.engine.spec.tilt_mode,
                                  self.engine.spec.fixed_tilt_deg).reshape(yaw.shape)
            sim = model(self.layout['x_m'], self.layout['y_m'], ws=ws,
                        wd=np.full(ws.size, self.wd), time=True, yaw=yaw, tilt=tilt,
                        pitch_offset_deg=pitch)
            guess = np.clip(sim.WS_eff.values, *self.engine.composite.ws_grid[[0,-1]])
        return (sim.WS_eff.values.T, sim.TI_eff.values.T*100, sim.Power.values.T/1.e6)

    def evaluate(self, commands, *, scalar=False):
        """A common candidate pool and one power value, with two load assessments."""
        x = np.atleast_2d(np.asarray(commands, dtype=float))
        if (x.ndim != 2 or x.shape[1] != 2*self.n or not len(x)
                or not np.isfinite(x).all() or np.any((x < self.low) | (x > self.high))):
            raise ValueError('Expected yaw [-20,20] and pitch [0,3] for every turbine, degrees')
        if scalar:
            if len(x) != 1:
                raise ValueError('Scalar verification takes one farm command at a time')
            frame = self.scalar(x[0])
            u, ti, pw = [frame[k].to_numpy()[None, :] for k in ('ws_eff_mps','ti_eff_pct','power_MW')]
        else:
            u, ti, pw = self.flow(x)
        if not np.isfinite(pw).all() or (pw.sum(axis=1) <= 0).any():
            raise ValueError('Invalid PyWake power')
        result = dict(x=x.copy(), u=u, ti=ti, pw=pw, power=pw.sum(axis=1))
        yaw, pitch = np.split(x, 2, axis=1)
        neutral = (x == 0.).all(axis=1)
        for model in MODELS:
            pred = self.loads.predict(yaw, pitch, u, ti, model=model)
            if neutral.any():
                match(pred['ratios'][neutral], 1., 'Greedy normalization', 1e-9)
                pred['ratios'][neutral] = 1.0  # exact identity, including tau=1
            result[model] = pred
        # The same eligible domain for both selections. Reject network input
        # clipping instead of optimizing on the artificial saturation boundary.
        result['clipped'] = np.logical_or(result['A']['clipped'], result['D']['clipped']).any(axis=1)
        return result

    def replay(self, command, batch):
        check = self.evaluate(command, scalar=True)
        for k in ['power', 'pw', 'u', 'ti']:
            match(check[k], batch[k], f'Batch/scalar {k}')
        for m in MODELS:
            match(check[m]['ratios'], batch[m]['ratios'], f'Batch/scalar {m} ratios', 1e-9)
        if not np.array_equal(check['clipped'], batch['clipped']):
            raise RuntimeError('Inconsistent domain check')
        return check
