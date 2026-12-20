"""Common-pool optimization of PyWake rotor power under local DEL constraints."""
import numpy as np
from scipy.optimize import differential_evolution
if __package__:
    from .farm import MODELS
else:
    from farm import MODELS


def limits(result, model):
    return result[model]['ratios'].max(axis=(1, 2))


def score(power, envelope, outside, tau):
    """Minimize. Feasible points always beat infeasible points, regardless of MW."""
    return np.where(outside, np.inf, np.where(envelope <= tau, -power, envelope-tau))


class Search:
    """Each point proposed by either search competes in BOTH selections."""

    def __init__(self, farm, tau, decimals=None):
        if not np.isfinite(tau) or tau < 1:
            raise ValueError('tau must be finite and at least 1 for the Greedy reference')
        self.farm, self.tau = farm, tau
        self.decimals = decimals
        if decimals is not None and (not 2 <= decimals <= 10 or
                not np.array_equal(farm.pmax.round(decimals),farm.pmax)):
            raise ValueError('Resolution must preserve archived Pmax anchors (2 to 10 decimals).')
        self.best = {}
        self.history = []
        self.evals = self.outside = 0
        self.accept(farm.refs, 'references')

    def accept(self, result, stage):
        self.evals += len(result['x'])
        self.outside += int(result['clipped'].sum())
        scores = {}
        for m in MODELS:
            worst = limits(result, m)
            s = score(result['power'], worst, result['clipped'], self.tau)
            scores[m] = s
            k = int(np.argmin(s))
            if s[k] < 0 and -s[k] > self.best.get(m, (0,))[0]:
                self.best[m] = (float(-s[k]), result['x'][k].copy(), stage, float(worst[k]))
        self.history.append(dict(case=self.farm.key, stage=stage, proposals=self.evals,
                                 clipped=self.outside, **{m+'_MW':self.best[m][0] for m in MODELS}))
        return scores

    def trial(self, commands, stage):
        x = np.clip(commands, self.farm.low, self.farm.high)
        if self.decimals is not None:
            x = np.round(x,self.decimals)  # before the wake calculation and both constraint tests
        return self.accept(self.farm.evaluate(x), stage)

    def global_search(self, seed, generations, popsize):
        f = self.farm
        dim = 2*f.n
        rng = np.random.default_rng(seed)
        size = max(8, popsize*dim)
        span = f.high-f.low
        # Both optimizers start from the same mixture of whole-box, small,
        # and sparse deviations from Greedy and the archived Pmax command.
        init = rng.uniform(f.low, f.high, (size, dim))
        q = size//4
        init[q:2*q] *= rng.uniform(.03, .4, (q,1))
        init[2*q:3*q] *= rng.random((q,dim)) < .2
        init[3*q:] = (rng.random((size-3*q,1))*f.pmax
                      + rng.normal(size=(size-3*q,dim))*span*.04)
        init[:4] = [f.zero, f.pmax, self.best['A'][1], self.best['D'][1]]
        bounds = list(zip(f.low, f.high))
        for m in MODELS:
            tag = f'DE_{m}_{seed}'
            def objective(population):
                return self.trial(np.atleast_2d(population.T), tag)[m]
            differential_evolution(objective, bounds, init=np.clip(init,f.low,f.high),
                                   seed=seed, vectorized=True, updating='deferred',
                                   maxiter=generations, tol=0., atol=0., polish=False)

    def local_search(self, steps):
        f = self.farm
        for level, (dy, dp) in enumerate(steps):
            for it in range(10):
                before = np.array([self.best[m][0] for m in MODELS])
                groups = []
                for m in MODELS:
                    x = self.best[m][1]
                    # Joint changes in yaw and pitch at one turbine, including
                    # returning either offset to zero. Test all turbines in a batch.
                    delta = np.array([(a,b) for a in (-dy,0.,dy) for b in (-dp,0.,dp)
                                      if a or b])
                    group = np.tile(x,(f.n,len(delta)+3,1))
                    for i in range(f.n):
                        ij = [i, f.n+i]
                        group[i,:len(delta)][:,ij] += delta
                        group[i,-3:,ij[0]] = [0., x[i], 0.]
                        group[i,-3:,ij[1]] = [x[f.n+i], 0., 0.]
                    groups.append(group.reshape(-1,2*f.n))
                    groups.append(x + np.geomspace(.0001, .9, 14)[:,None]*(f.pmax-x))
                trial = np.unique(np.clip(np.vstack(groups),f.low,f.high),axis=0)
                self.trial(trial, f'refine_{level}_{it}')
                if all(self.best[m][0] <= before[i]+1.e-10 for i,m in enumerate(MODELS)):
                    break

    def run(self, seeds, generations, popsize):
        # Greedy and Pmax were screened in __init__. Do not assume feasibility
        # varies monotonically with the fraction of a command.
        self.trial(np.linspace(self.farm.zero,self.farm.pmax,101), 'scale')
        for seed in seeds:
            self.global_search(seed, generations, popsize)
        self.local_search([(5.,1.), (1.,.25), (.25,.05), (.05,.01), (.01,.002)])
        return self.best
