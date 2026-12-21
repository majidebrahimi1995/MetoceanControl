"""Non-production checks of the scheduler interface and stage hand-off."""

from pathlib import Path
import os
import subprocess
import tempfile
import unittest
from zipfile import ZipFile

import cluster72 as driver


class Cluster(unittest.TestCase):
    def test_serial_and_parallel_preserve_order(self):
        for size in (1, 2):
            self.assertEqual(driver.run_tasks(abs, [-5, -1, 3], size, "toy"), [5, 1, 3])
        self.assertEqual(driver.run_tasks(abs, [], 72, "empty"), [])

    def test_stage_handoff_and_recovery(self):
        frozen = {"assets": "synthetic"}
        config = dict(stage="sensitivity", frozen=frozen)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sensitivity_99"
            with driver.locked(out, config):
                with self.assertRaises(BlockingIOError), driver.locked(out, config):
                    pass
                for name in ("warm", "recommendations"):
                    (out / (name + ".csv")).write_text("test\n")
                decision = dict(
                    population=84,
                    generations=300,
                    plateau_confirmed=True,
                    problems=64,
                    warm_sha256=driver.file_digest(out / "warm.csv"),
                )
                driver.atomic_json(out / "decision.json", decision)
                status = dict(
                    decision_sha256=driver.file_digest(out / "decision.json"),
                    recommendations_sha256=driver.file_digest(
                        out / "recommendations.csv"
                    ),
                )
                driver.atomic_json(out / "completed.json", status)
            with driver.locked(out, config):
                driver.bundle(out)
            with ZipFile(out.with_suffix(".zip")) as z:
                self.assertEqual(z.testzip(), None)
                self.assertIn("warm.csv", z.namelist())
                self.assertNotIn(".lock", z.namelist())
            self.assertEqual(driver.from_sensitivity(out, frozen), (300, status))
            self.assertEqual(driver.from_sensitivity(None, frozen), (200, None))
            with self.assertRaises(ValueError), driver.locked(out, dict(stage="sweep")):
                pass
            (out / "warm.csv").write_text("changed\n")
            with self.assertRaises(ValueError):
                driver.from_sensitivity(out, frozen)

    def test_sge_arguments_without_submitting(self):
        launcher = Path(__file__).with_name("run72.sge").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "Chapter5_sweep_inputs.zip").touch()
            env = dict(
                PATH=os.environ["PATH"],
                PYTHON="/bin/echo",
                JOB_ID="125",
                TMPDIR=tmp,
                NSLOTS="72",
            )

            def launch(*args):
                return subprocess.run(
                    ["bash", str(launcher), *args],
                    cwd=path,
                    env=env,
                    text=True,
                    capture_output=True,
                    check=True,
                ).stdout

            self.assertIn(
                "sensitivity --workers 72 --out results/sensitivity_125",
                launch("sensitivity"),
            )
            self.assertIn("--sensitivity results/sensitivity_99", launch("sweep", "99"))
            self.assertNotIn("--sensitivity", launch("sweep", "default"))
            env.update(NHOSTS="2")
            with self.assertRaises(subprocess.CalledProcessError):
                launch("sensitivity")


if __name__ == "__main__":
    unittest.main()
