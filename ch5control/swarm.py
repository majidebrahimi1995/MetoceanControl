"""Global-best particle swarm comparison for the four primary design problems."""

import numpy as np
from strategy_search import MAIN, paired, scores


def swarm(c, seed, population, generations, callback):
    """Run one restart on the campaign's command grid and report each generation.

    The eight swarms have independent leaders. Campaign.trial archives every
    proposal for subsequent selection under both models. Generation 0 includes
    the anchors and initial particles. Fixed coefficients let one long run
    reproduce shorter runs at its checkpoints.
    """
    if population < 8 or generations < 1:
        raise ValueError("Need at least eight particles and one generation")
    f = c.f
    rng = np.random.default_rng(seed)
    guides = paired(MAIN.values())
    groups, k, d = len(guides), population, len(f.zero)
    span = f.high - f.low

    x = c.initialize(rng, population, guides)

    def evaluate(points):
        rounded, z = c.trial(points.reshape(-1, d))
        cost = [
            scores(part, model, policy, c.pmax)
            for (model, policy), part in zip(guides, np.split(z, groups))
        ]
        return (
            rounded.reshape(groups, k, d),
            np.asarray(cost).transpose(1, 0, 2),
            z[:, 0].reshape(groups, k),
        )

    x, (v, obj), power = evaluate(x)
    # Personal bests must not alias the immutable trial history.
    personal = x.copy()
    power = power.copy()
    velocity = rng.uniform(-0.02, 0.02, x.shape) * span
    limit = 0.20 * span
    callback(0)
    for generation in range(1, generations + 1):
        leader = np.lexsort((-power, obj, v), axis=1)[:, :1]
        social = personal[np.arange(groups)[:, None], leader]
        velocity = (
            0.7298 * velocity
            + 1.49618 * rng.random(x.shape) * (personal - x)
            + 1.49618 * rng.random(x.shape) * (social - x)
        )
        velocity = np.clip(velocity, -limit, limit)
        proposal = x + velocity
        # The evaluator snaps positions to the grid. Stop outward motion at a bound.
        velocity[(proposal < f.low) | (proposal > f.high)] = 0.0
        x, (tv, to), tp = evaluate(proposal)
        better = (tv < v) | ((tv == v) & ((to < obj) | ((to == obj) & (tp >= power))))
        for old, new in ((personal, x), (v, tv), (obj, to), (power, tp)):
            old[better] = new[better]
        callback(generation)
