# Chapter 5 sensitivity and constraint sweep

Use the two stages separately. Start with **sensitivity** and review the scores before submitting **sweep**. Both use the frozen PyWake model from calibration job 674612, models A and D, and all eight cases. The SGE launcher requests 72 slots in the single-host `smp` environment on `meccsys2.q@node-m-15.local`. It never submits FAST.Farm runs.

## 1. Submit sensitivity

From the repository root on branch `chapter5/four-strategies`, use the cluster environment already configured in [run72.sge](run72.sge). The sensitivity job has no external data dependency beyond the repository and the installed environment.

```bash
sens=$(qsub -terse ch5control/run72.sge sensitivity) &&
echo "Sensitivity job $sens in $PWD"
qstat -u "$USER"
```

If the Python environment is elsewhere, use `qsub -terse -v PYTHON=/absolute/path/to/python ch5control/run72.sge sensitivity`. See [requirements.txt](requirements.txt) for the numerical environment. To request fewer slots, put `-pe smp 36` before the script name. The launcher takes the worker count from NSLOTS and limits numerical libraries to one thread per process.

Check the scheduler log with `tail -40 "ch5_72.o${sens}"`. On completion inspect the following outputs.

```bash
cat "results/sensitivity_${sens}/decision.json"
ls -lh "results/sensitivity_${sens}.zip"
```

Keep the original results directory. The ZIP is a compact copy for review. It contains sensitivity.png, per_seed.csv, sensitivity.csv, stability.csv, recommendations.csv, decision.json, warm.csv and the checkpoint decisions. The per-generation restart files remain on the cluster.

### How to decide on a budget

- DE uses 84 members per model and strategy, with 16 optimizer seeds for each of the eight cases. Each of the 128 jobs follows eight populations through 500 generations. Proposals can compete for multiple designs. The first eight seeds are a subset of the 16.
- At generations 100, 200, 300, 400 and 500, the two seed counts receive the same local refinement schedule. Those 80 tasks start from saved checkpoints without changing the later DE trajectory. Compare the raw, separately refined and best refined scores so far.
- The suggested budget is the earliest tested G of at least 200 where the gain from G−100 through 500 is at most 0.01 percentage points for both seed counts in both raw and cumulative refined scores. Take the maximum recommendation over the 64 main comparisons. The power gap uses points of archived Pmax, and the fatigue gap uses points of the targeted Greedy DEL. S1 and S2 still maximize absolute MW.
- If the last interval exceeds the tolerance, 500 is a ceiling and the comparison is marked unconfirmed. Seed sensitivity is a separate flag comparing eight with 16 seeds at 500. Check these flags before scaling up. These tests describe numerical stability for four main strategies. They cannot establish a global optimum or guarantee stability at other constraints.

## 2. Submit the full sweep

Place the private **Chapter5_sweep_inputs.zip** in the parent directory of the repository, without extracting it. Alternatively, use the original **Chapter5_convergence.zip** from the eight-case convergence study. The small archive has the same command columns, settings and bounds. All 373 case–command pairs are evaluated again. No unpublished decisions are stored in the repository. The launcher also checks the repository root and accepts `-v ARCHIVE=/absolute/path/to/file.zip`.

Keep the same checkout and environment. Set `sens` to the completed sensitivity job number if you opened a new shell. This command uses decision.json and both banks of selected commands to initialize the sweep.

```bash
test -f "results/sensitivity_${sens}/completed.json" &&
job=$(qsub -terse ch5control/run72.sge sweep "$sens") &&
echo "Sweep job $job"
qstat -u "$USER"
```

To choose a fixed budget after reviewing the study, use `qsub -terse -v GENERATIONS=300 ch5control/run72.sge sweep "$sens"` with 200, 300, 400 or 500. To use the plan's original 200 generations without sensitivity input, use `qsub -terse ch5control/run72.sge sweep default`. Neither option changes the registered thresholds.

| Family | Objective | Grid per case and predictor |
| --- | --- | --- |
| S1 and S2 | Maximize farm rotor power in MW | 21 common turbine-level DEL caps from 0.970 to 1.070 in steps of 0.005. The two main caps are 1.010 and 1.025. |
| S3 | Minimize the largest Greedy-normalized DEL over all turbines and all four channels | 11 minimum power floors |
| S4 | Minimize the largest turbine FTmax ratio | 11 floors crossed with structural caps 1.000, 1.010, 1.025 and 1.050 |

The floors in percent of archived Pmax are 94, 97, 98, 98.25, 98.50, 98.75, 99, 99.25, 99.50, 99.75 and 100. At 100%, a command can exceed the archived reference. The main S3 and S4 floor is 99% and the main S4 structural cap is 1.025. A power floor is a minimum. Retained power and change relative to Greedy are reported separately.

- The expected archive screen covers 592 prior settings with 510 verified, 74 excluded by the first-rotor bound on the 0.01° grid, and eight unresolved. Of the 624 new settings, 479 have feasible archived starts. The 145 others remain open at screening.
- Each of the 624 new and eight previously unresolved settings gets eight fresh DE restarts followed by local refinement. A worker evaluates the eight independent populations in a single batch per generation. The second group of settings can start from adjacent limits solved by the first group. The two predictors share the same power calculation and control bounds. Yaw is in [−20, 20] degrees, blade pitch offset in [0, 3] degrees, and both are rounded to 0.01° before evaluation.
- One follow-up round adds eight fresh restarts to settings still unresolved or sensitive to feasibility, seed selection or late improvements over the last 100 generations. It also covers main settings flagged by sensitivity and fatigue settings within 0.01 points of zero or bracketing a sign change along either constraint axis. The reasons and actual restart counts are recorded per setting.
- Pool candidates by case, cross-evaluate under A and D and replay the final commands through the scalar path. Check 1,648 adjacent comparisons for consistency when constraints relax. A missing feasible command remains unresolved unless covered by the first-rotor proof. FTmax uses the largest of the three line means at each operating point. Each line's change is reported separately for model D.

## 3. Inspect and resume

The completed sweep writes `results/sweep_JOBID.zip` and the matching directory. Start with strategies.csv (1,216 rows), screening.csv (64 main rows) and figures/. Follow command_id to commands/ and turbines.csv. The forecasts under both models are available for the same command. Review histories.csv.gz and restarts.csv for search diagnostics. The score objective_min is negative MW for power maximization, or the targeted DEL ratio for fatigue minimization. Proposal counts include repeated proposals. The command files use positive pitch offsets and signed yaw in degrees in the original turbine order.

The suggested validation_candidates.csv first compares A and D at S2 in 1T, 5S and 1S, then lists provisional reserve pairs for 1T and 5S. With five matched environmental seeds per command the upper budget is 30 plus 20 runs if matched Greedy and Pmax references can be reused. Deduplicate commands and verify the environmental references before fixing the shortlist. Optimization seeds do not represent turbulent inflow or wave realizations.

To restart an interrupted job in the same directory, choose the matching command below.

```bash
qsub -terse -v RESUME="results/sensitivity_${sens}" ch5control/run72.sge sensitivity
qsub -terse -v RESUME="results/sweep_${job}" ch5control/run72.sge sweep "$sens"
```

Only resubmit the interrupted stage. Keep the old result directory name when passing the sensitivity job number to the next stage. Resume reuses completed checkpoints, rejects mismatched configuration and prevents concurrent writers. The completed.json marker indicates that the numerical stage and figures finished. A repeated submission against a completed directory refreshes its review ZIP.

For inspection without a production search, run the following in the configured environment. The check command replays archived commands only.

```bash
python ch5control/cluster72.py plan
python ch5control/cluster72.py check --archive ../Chapter5_sweep_inputs.zip
(cd ch5control && python -m unittest test_cluster72 test_sensitivity72 test_sweep72 test_sweep_de)
```
