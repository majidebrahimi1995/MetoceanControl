"""Small deterministic tests on an artificial one-turbine objective only."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sensitivity72 as study

# isort: split
import numpy as np
import pandas as pd

from strategy_search import MAIN, Campaign


class ToyFarm:
    def __init__(self, key):
        self.key = key
        self.case = SimpleNamespace(farm="toy")
        self.n = 1
        self.low = np.array([-1.0, 0.0])
        self.high = np.array([1.0, 1.0])
        self.zero = self.pmax = np.zeros(2)
        self.refs = {"power": [1.0, 1.0]}

    def evaluate(self, x):
        loss = np.sum((x - [0.06, 0.02]) ** 2, axis=1)
        loads = {
            "ratios": np.broadcast_to(1 + 0.1 * loss[:, None, None], (len(x), 1, 4))
        }
        return {
            "power": 1.1 - 0.07 * loss,
            "clipped": np.zeros(len(x), bool),
            "A": loads,
            "D": loads,
        }


def fake_replay(farm, cmd, model, policy):
    result = farm.evaluate(cmd[None])
    power = result["power"][0]
    ratio = result[model]["ratios"].max()
    return {
        "power_MW": power,
        "retained_pct": power * 100,
        "overall_peak_pct": 100 * (ratio - 1),
        "FTmax_peak_pct": 100 * (ratio - 1),
    }


def artificial_table(raw, polished):
    return pd.DataFrame(
        {
            "case": "mock",
            "model": "D",
            "strategy": "S4",
            "restarts": bank,
            "generation": g,
            "raw_pp": raw[i],
            "refined_pp": polished[i],
        }
        for bank in (8, 16)
        for i, g in enumerate(study.CHECKPOINTS)
    )


class SensitivityTests(unittest.TestCase):
    def test_budget_and_independent_local_scores(self):
        df = artificial_table(
            [1, 0.3, 0.299, 0.295, 0.295], [0.6, 0.21, 0.25, 0.204, 0.206]
        )
        table, _, rec = study._summarize(df)
        self.assertEqual(rec.generations.item(), 300)
        self.assertTrue(rec.plateau_confirmed.item())
        np.testing.assert_allclose(
            table.cumulative_pp[:5], [0.6, 0.21, 0.21, 0.204, 0.204]
        )
        self.assertLess(table.gain_refined_pp.iloc[2], 0)

    def test_late_improvement_is_not_a_plateau(self):
        df = artificial_table([1, 0.8, 0.8, 0.8, 0.7], [0.5] * 5)
        df.loc[df.restarts == 16, "raw_pp"] -= 0.02
        _, stability, rec = study._summarize(df)
        self.assertEqual(rec.generations.item(), 500)
        self.assertFalse(rec.plateau_confirmed.item())
        self.assertTrue(rec.seed_sensitive.item())
        self.assertTrue(stability.seed_sensitive.all())
        with self.assertRaises(ValueError):
            study._summarize(df.iloc[:-1])

    def test_mock_pipeline_and_reuse(self):
        def fake_map(fn, jobs, workers, label):
            return [fn(job) for job in jobs]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, cluster72=SimpleNamespace(run_tasks=fake_map)),
            patch.object(study, "Farm", ToyFarm),
            patch.object(study, "check_parity"),
            patch.object(study, "check_assets"),
            patch.object(study, "cases", return_value={"toy": None}),
            patch.object(study, "replay", fake_replay),
            patch.object(study, "POPULATION", 8),
            patch.object(study, "CHECKPOINTS", (1, 2, 3)),
            patch.object(study, "PASSES", 1),
            patch(
                "strategy_search.initial",
                return_value=np.array([[0.0, 0.0], [1.0, 1.0]]),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(tmp)
            decision = study.run(out, 1)
            self.assertEqual(decision["problems"], 8)
            self.assertEqual(len(pd.read_csv(out / "warm.csv")), 16)
            self.assertEqual(len(pd.read_csv(out / "sensitivity.csv")), 48)
            self.assertEqual(len(pd.read_csv(out / "per_seed.csv")), 384)
            with (
                patch.object(Campaign, "evolve", side_effect=AssertionError),
                patch.object(Campaign, "refine", side_effect=AssertionError),
            ):
                self.assertEqual(decision, study.run(out, 1))
            self.assertEqual(
                decision["generations"],
                json.loads((out / "decision.json").read_text())["generations"],
            )
            # Clearing the DE archive in each callback must preserve the same final winners.
            seed = study.SEEDS[0]
            full = Campaign(ToyFarm("toy"))
            full.evolve(seed, study.Budget(8, 3), policies=MAIN.values())
            with np.load(out / "histories" / f"toy_{seed}.npz") as data:
                np.testing.assert_array_equal(
                    np.unique(data["x"][-1], axis=0), full.finalists(MAIN.values())
                )
            # Bad checkpoints cannot produce a stale decision.
            (out / "histories" / f"toy_{seed}.npz").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                study.run(out, 1)
            self.assertFalse((out / "decision.json").exists())


if __name__ == "__main__":
    unittest.main()
