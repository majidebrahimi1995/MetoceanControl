"""One-node Chapter 5 campaign driver. See SWEEP72.md for the two submissions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

# Set before importing the numerical stack. Use one numerical thread per process.
for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[var] = "1"

from optimize import check_assets, cases, HERE
from strategies import file_digest


def run_tasks(function, iterable, workers, label):
    """Dynamic scheduling with deterministic output order and bounded concurrency."""
    tasks = list(iterable)
    if not tasks:
        return []
    size = min(len(tasks), workers)
    if size < 1:
        raise ValueError("At least one worker required")
    start = time.monotonic()
    print(f"{label} | {len(tasks)} tasks | {size} processes", flush=True)
    results = [None] * len(tasks)
    step = max(1, len(tasks) // 20)
    if size == 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=size) as pool:
        indices = {pool.submit(function, task): i for i, task in enumerate(tasks)}
        try:
            for n, future in enumerate(as_completed(indices), 1):
                results[indices[future]] = future.result()
                if n % step == 0 or n == len(tasks):
                    print(
                        f"{label} | {n}/{len(tasks)} | {time.monotonic() - start:.1f} s",
                        flush=True,
                    )
        except BaseException:
            for job in indices:
                job.cancel()
            raise
    return results


def atomic_json(path, value):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def fingerprint():
    names = [
        "cluster72.py",
        "sensitivity72.py",
        "sweep72.py",
        "sweep_de.py",
        "sweep_report.py",
        "farm.py",
        "model.py",
        "benchmark.py",
        "challenge.py",
        "strategies.py",
        "strategy_search.py",
        "optimize.py",
        "front_bound.py",
        "../chapter4/pmax/optimize.py",
        "../chapter4/selected_pywake.py",
        "../chapter4/joint_pywake.py",
        "../pywake/calibration/calibrate_pywake_t2.py",
        "example_runs/grid_2dp/setpoints_A.csv",
        "example_runs/grid_2dp/setpoints_D.csv",
    ]
    return dict(
        assets=check_assets(),
        sources={name: file_digest(HERE / name) for name in names},
        cases=list(cases()),
        python=sys.version.split()[0],
        versions={
            k: version(k)
            for k in ("py-wake", "numpy", "pandas", "scipy", "xarray", "h5py")
        },
    )


@contextmanager
def locked(out, settings):
    """Same job may resume. Never reuse results under a different model or budget."""
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "settings.json"
        if path.exists():
            if json.loads(path.read_text()) != settings:
                raise ValueError("Output directory belongs to another configuration")
        else:
            if any(
                p.name not in (".lock", "settings.partial.json") for p in out.iterdir()
            ):
                raise ValueError("Unrecognized output directory")
            atomic_json(path, settings)
        yield


def from_sensitivity(folder, frozen):
    if not folder:
        return 200, None
    status = json.loads((folder / "completed.json").read_text())
    settings = json.loads((folder / "settings.json").read_text())
    path = folder / "decision.json"
    d = json.loads(path.read_text())
    if (
        settings != dict(stage="sensitivity", frozen=frozen)
        or status.get("decision_sha256") != file_digest(path)
        or d["warm_sha256"] != file_digest(folder / "warm.csv")
        or status.get("recommendations_sha256")
        != file_digest(folder / "recommendations.csv")
        or d["problems"] != 64
        or d["population"] != 84
        or d["generations"] not in (200, 300, 400, 500)
    ):
        raise ValueError("Incomplete or incompatible sensitivity results")
    if not d["plateau_confirmed"]:
        print(
            f"Budget ceiling reached for {d['unconfirmed_count']} problems. Convergence unconfirmed.",
            flush=True,
        )
    return d["generations"], status


def bundle(out):
    """Portable results for review. Keep raw restart checkpoints on the cluster."""
    path = out.parent / (out.name + ".zip")
    tmp = path.with_suffix(".partial.zip")
    members = [p for p in out.iterdir() if p.suffix in {".json", ".csv", ".gz", ".png"}]
    members += list((out / "figures").glob("*.png")) + list(
        (out / "commands").glob("*.csv")
    )
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for p in sorted(members):
            if ".partial." not in p.name:
                z.write(p, p.relative_to(out))
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise OSError("Results ZIP failed integrity check")
    tmp.replace(path)
    print(f"Review ZIP {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "check", "sensitivity", "sweep"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", 1)))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--sensitivity", type=Path)
    parser.add_argument("--generations", type=int, choices=(200, 300, 400, 500))
    a = parser.parse_args()
    if a.workers < 1 or a.workers > int(os.environ.get("NSLOTS", a.workers)):
        parser.error("Use a positive worker count up to the number of allocated slots")
    import sweep72

    if a.stage == "plan":
        print(json.dumps(sweep72.design(), indent=2))
        return
    if a.stage in ("check", "sweep") and (not a.archive or not a.archive.is_file()):
        parser.error(
            "Supply --archive Chapter5_sweep_inputs.zip or the original Chapter5_convergence.zip"
        )
    frozen = fingerprint()
    if a.stage == "check":
        sweep72.screen(a.archive, a.workers)
        return
    if not a.out:
        parser.error("--out is required")
    out = a.out.resolve()
    settings = dict(stage=a.stage, frozen=frozen)
    if a.stage == "sweep":
        generations, source = from_sensitivity(a.sensitivity, frozen)
        settings.update(
            generations=a.generations or generations,
            archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
            sensitivity=source,
        )
    elif a.sensitivity or a.generations:
        parser.error("Only sweep accepts --sensitivity and --generations")
    print(
        f"{a.stage} | {out} | {a.workers} workers | PyWake {frozen['versions']['py-wake']}",
        flush=True,
    )
    with locked(out, settings):
        marker = out / "completed.json"
        if marker.is_file():
            bundle(out)
            print(f"Previously completed at {out}")
            return
        if a.stage == "sensitivity":
            import sensitivity72

            sensitivity72.run(out, a.workers)
            from sensitivity_figure import make_figure

            make_figure(out)
            status = {
                "decision_sha256": file_digest(out / "decision.json"),
                "recommendations_sha256": file_digest(out / "recommendations.csv"),
            }
        else:
            status = sweep72.run(
                out, a.workers, a.archive, a.sensitivity, settings["generations"]
            )
            from sweep_figures import make_figures

            make_figures(out)
        atomic_json(marker, status)
        bundle(out)
        print(f"Completed {out}", flush=True)


if __name__ == "__main__":
    main()
