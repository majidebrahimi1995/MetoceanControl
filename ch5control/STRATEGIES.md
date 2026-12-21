# Four static yaw and pitch strategies

For the eight-seed study, DE and PSO comparison, expanded power floors and final grid check, see [Convergence study](CONVERGENCE.md).

Run the following from the repository root with the Python environment in [requirements.txt](requirements.txt). The existing [single-cap search](README.md) remains available. Keep each campaign in a new directory.

```bash
python ch5control/test_control.py
python ch5control/test_strategies.py
python ch5control/strategies.py --workers 4 --out results/s1234
python ch5control/strategies.py --verify-only --out results/s1234
```

By default, the search covers 1T, 3T, 4T, 5T, 1S, 3S, 4S and 5S, with 11 turbines in Tampen_full and 12 in Staggered. For a smaller trial, add `--cases 1T 5S`. The two load models share the calibrated PyWake farm power from job 674612. This program never runs FAST.Farm.

## Decision rules

Each turbine gets one signed yaw offset in [−20, 20] degrees and one blade pitch offset in [0, 3] degrees. Round each proposal to 0.01 degrees before prediction. All ratios divide a turbine's predicted DEL by the Greedy DEL for the same turbine, channel and predictor. Structural channels are tower base, blade root and tower top at the yaw bearing. FTmax is the maximum of the three line means at each operating point. Model A predicts FTmax directly. Model D reconstructs the lines and uses measured Greedy references for the lines and tower base.

| ID | Scalar objective | Design constraints |
| --- | --- | --- |
| S1 | Maximize total rotor power in MW | Every turbine and all four channels at most 1.010 |
| S2 | Maximize total rotor power in MW | Every turbine and all four channels at most 1.025 |
| S3 | Minimize the largest of all four ratios across all turbines | Power at least 99% of archived Pmax |
| S4 | Minimize the largest FTmax ratio across turbines | Power at least 99% of archived Pmax and all structural ratios at most 1.025 |

S3 has no DEL cap. S4 has no FTmax cap. No design caps each line relative to its own Greedy value. The common count above 1.025 is a separate diagnostic. A and D enforce their own design constraints independently and score the same pool. Both exclude commands that clip network inputs. The archived joint Pmax for each case stays fixed throughout the search. A tiny gain above that reference is possible.

## Search and reproducibility

Each case and seed has independent differential evolution populations for both models. Eight single-objective searches per model target the four main designs, a power cap of 1.070, the unconstrained worst-ratio minimum, and S4 with 98% and 99.5% power floors. Each population uses best/1/bin with distinct difference indices, mutation weight uniform in [0.4, 0.95] and crossover probability uniform in [0.18, 0.88] per generation and population. Initial populations combine promising commands, perturbed commands and uniform samples. The common starting pool includes Greedy, archived Pmax, their interpolation, uniform controls and the repository's two-decimal A and D commands.

Feasible points outrank infeasible ones. Infeasible guides minimize the largest positive design violation. Equal load objectives prefer higher MW. Local search adjusts individual yaw and pitch jointly at five step sizes. Pool the best feasible commands for every policy from every restart, refine the sweep, then refine S1–S4 again. A feasible finalist for any listed policy can win under either model. The sensitivity curves use this shared search and refinement. Each threshold does not have a dedicated DE population.

The sensitivity grid spans 0.970 to 1.070 by 0.005. For S3 and S4 the floors are 98%, 99% and 99.5%. There is also a no-floor S3 diagnostic. If the necessary first-rotor condition rules out a power cap by more than 1e-9, the status is `excluded_by_upstream_bound`. The bound enumerates all 1,204,301 yaw and pitch pairs at that rotor and checks the downwind model assumptions and scalar response. Its scope is the frozen model on this command grid. Otherwise an unsuccessful search is marked `no_feasible_command_found`. No substitute command is exported. The option `--skip-bound` leaves all unsuccessful thresholds unresolved.

Default production settings use 56 individuals per population, 100 generations, up to five local passes per main step size and seeds 1103, 2207, 3301 and 4409. Override them with `--population`, `--generations`, `--local-passes` and `--seeds`. These seeds are independent of FAST.Farm wind and wave realizations.

To repeat the search-budget comparison, run

```bash
python ch5control/tune_strategies.py --workers 6 --out results/s1234_tuning
```

The default comparison uses 1T, 4T and 5S, both load models, four objectives and two common seeds. It holds out any optional prior campaign commands. Compare the better of the two restarts per setting against the best observed value for the same problem. For S1 and S2 the gap is in percentage points of archived Pmax, and for S3 and S4 in percentage points of the targeted DEL change. The reported gap measures search sensitivity, with no global guarantee. On this 24-problem comparison the maximum gaps were 1.0940 (32 × 40), 0.4101 (56 × 60), 0.7029 (84 × 40) and 0.0108 (56 × 100). The longest search used more evaluations. Inspect `by_problem.csv` for seed spread and yaw and pitch variation before choosing commands.

Optional warm starts take the form `--warm-start PATH`. The CSV needs the columns `case,id,farm,turbine,yaw_deg,pitch_offset_deg` and one complete turbine set per case and ID. Only the decisions are read. The run recomputes all predictions. For the accompanying results use the supplied warm_starts.csv, which also includes previous study and tuning finalists. A fresh run without this file uses the built-in starting pool and may differ.

## SGE

The new launcher requests 16 shared slots on meccsys1.q at node-m-9.local and uses one numeric thread per worker. Submit **one** of the commands below. The third example resumes an interrupted default run. Include the same WARM_START value if used originally.

```bash
qsub -terse ch5control/run_strategies.sge
qsub -terse -v WARM_START=/absolute/path/to/warm_starts.csv ch5control/run_strategies.sge
qsub -terse -v RESUME_DIR=results/strategies_123456 ch5control/run_strategies.sge
```

The launcher writes to `results/strategies_JOBID`. Override the interpreter via `-v PYTHON=/absolute/path/to/python`. Locally, append `--resume` to an interrupted command with the original options. Each finished case and seed writes an atomic checkpoint. Resume checks the saved settings and hashes. The worker count can change. Run verification on a completed directory using `--verify-only`.

## Reading results

- Start with `screening.csv` for S1–S4. Select `commands/<command_id>.csv` for one complete static farm command. Exact duplicates in the same case share a file. The units are degrees. The controller may require a conversion.
- `pilot.csv` lists proposed comparisons in 1T and 5S. Stage 1 compares A and D for S2, stage 2 adds D for S1, and stage 3 adds D for S3 and S4. Count distinct IDs and check executed commands and conditions before reusing prior runs.
- `strategies.csv` includes the sweep, diagnostics and references. Join with `turbines.csv` by command_id for turbine predictions, inflow, both load models and estimated individual lines. The line estimates always come from D.
- `bounds.csv` gives the first-rotor minima. `convergence.csv` tracks S1–S4 before and after local refinement for each seed and after pooling. `counts.csv` counts proposals including repeats. `settings.json` records settings, dependencies and hashes. `run.json` is written only after replay of the exported main commands.
- The scalar verifier checks each command against the design that selected it. Treat `verified` as reduced-model feasibility only. Compare realized power, maximum ratios and individual lines with matched FAST.Farm seeds. Inspect the executed heading, line IDs and pitch and yaw offsets. 3T repeats Greedy at archived Pmax. The archived 3S controlled outputs duplicated Greedy despite requested offsets. Resolve that discrepancy before using 3S for response validation.
