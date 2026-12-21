# Convergence study with eight initial restarts and targeted follow-up

Use this study to check search sensitivity before committing to FAST.Farm runs. The original single-cap runner and the [four-strategy workflow](STRATEGIES.md) remain available. PyWake job 674612, A and D, Greedy, archived Pmax, turbine order and the 0.01-degree grid are unchanged. Only optimization seeds vary. They do not represent turbulent wind or wave realizations.

## One score per search, a family of compromises

| Main strategy | Optimize one scalar | Limit held fixed | Sensitivity study |
| --- | --- | --- | --- |
| S1 | Maximize rotor MW summed over turbines | All local DEL ratios ≤ 1.010 | Common cap from 0.970 to 1.070 in 0.005 steps |
| S2 | Maximize the same power | All local DEL ratios ≤ 1.025 | Same cap grid as S1 |
| S3 | Minimize the largest turbine and channel DEL ratio | Power ≥ 99% of archived Pmax | Power floor from 98% to 99.75% in 0.25-point steps |
| S4 | Minimize the largest turbine FTmax ratio | Same 99% floor and each structural ratio ≤ 1.025 | Same floor grid as S3, structural cap fixed |

S1 and S2 are two points on one curve. The S3 and S4 curves have different load objectives. FTmax is the maximum of the three line means at each operating point. An individual line can exceed its own Greedy baseline even if FTmax falls. Each search solves a constrained single-objective problem. The discrete curves come from changing one constraint, the epsilon-constraint method. They do not establish the entire Pareto front.

## Run

From the repository root in the existing PyWake environment, run the tests and submit the new 16-slot SGE script. The default queue is meccsys1.q at node-m-9.local.

```bash
python -m unittest discover -s ch5control -p 'test_*.py'
qsub -terse ch5control/run_convergence.sge
```

To include earlier commands for final refinement, use the alternative below with an accessible CSV containing id, case, farm, turbine, yaw_deg and pitch_offset_deg. The accompanying results supply prior.csv with the exported decisions of the previous warm-start study and job 683092. Only commands enter the final pool. Tuning and the five transfer cases never read this file.

```bash
qsub -terse -v WARM_START=/absolute/path/to/prior.csv ch5control/run_convergence.sge
```

The launcher writes to results/convergence_JOBID. For a local run, use the Python commands in [run_convergence.sge](run_convergence.sge) with a suitable worker count. Each independent benchmark writes its own atomic NPZ file. Repeat a benchmark with the same arguments to complete missing restarts after interruption. The program checks input and code hashes. Report and polish steps expect new output directories. Once completed, replay the main exported commands with the following command.

```bash
python ch5control/strategies.py --verify-only --out results/convergence_JOBID/final
```

## Interpretation

1. **Tuning.** On 1T, 4T and 5S, run DE populations of 56, 84 and 112 per strategy and predictor, all with the same eight seeds. Each restart contains eight parallel populations, A and D times four main designs. Every proposal competes under all eight designs. This differs from the original runner, which also dedicated populations to auxiliary levels. Preserve each generation's best feasible decision and count proposals including initialization and repeats. Use generations 50, 100, 150 and 200 as nested checkpoints on each path. Compare the first four seeds and all eight before any local search.
2. **Selection.** On these 24 problems, compare each DE result with the best sampled DE result for that problem. Use the loss in percentage points of Pmax for S1/S2, or the increase in the targeted DEL change in percentage points for S3/S4. Choose the population minimizing the worst of these gaps at 200 generations and eight seeds. Use mean gap and then population size to break ties. This is one decision rule across the four strategies. Larger budgets cost more. The gaps are empirical and cannot bound the distance to a global optimum.
3. **Independent algorithm check.** Compare synchronous global-best particle swarm optimization and DE at population 56, with identical initial positions and proposal budgets. PSO uses inertia 0.7298 and two acceleration coefficients of 1.49618. It starts velocities within ±2% of the command range and caps them at ±20%. Positive advantage_DE_pp in paired_pso.csv favors DE. The search_convergence figure uses the best observed value across both algorithms as its reference, whereas de_budgets.csv isolates DE.
4. **Transfer.** Hold the chosen population fixed and run eight restarts on each of 3T, 5T, 1S, 3S and 4S. The tuning choice is never refitted here. The selected_seed_checks table reports the gain over the first four restarts and the sensitivity across all 70 subsets of four. These subsets overlap. They are descriptive and cannot be treated as 70 independent experiments.
5. **First selection.** Pool sampled finalists across runs, earlier decisions if supplied, and the standard anchors for each case. Recompute the predictions. Refine both the threshold sweep and the power-floor sweep by local changes, then refine S1–S4 at five step sizes. Secondary points use the shared candidate pool and local search. In this first pass, only the four main designs have dedicated populations. A separate diagnostic removes the S3 floor. All four main selections undergo further joint yaw and pitch changes at one turbine at a time until a full round finds no improving move. The last round proves stationarity only within those valid one-turbine grid moves. Coordinated changes at multiple turbines or larger jumps can still help.
6. **Targeted follow-up.** For every case, give an objective and threshold eight additional DE restarts if the first selection found no feasible command without an exclusion proof, or if dropping a single seed from the chosen DE configuration changes the best score by more than 0.01 percentage points. Trigger on either model and run both. This follow-up uses population 84, 200 generations, five local passes and the first selection as warm starts. The eight new seeds are listed in challenge/settings.json. These searches are conditional on the earlier results. Keep them separate from the initial seed comparison. Pool their finalists with the first selection and the benchmark finalists, then repeat refinement and the one-turbine grid check for the final decisions.
7. **Verification.** Scalar PyWake replays the final commands. The first-rotor test can exclude a cap on this grid. Other unsuccessful searches are explicitly unresolved. No new FAST.Farm simulations are run. Verify actual yaw and pitch offsets, heading and mooring-line conventions and matched seeds before interpreting high-fidelity results.

## Files

Use analysis/de_budgets.csv and analysis/de_by_strategy.csv for comparisons. The generation histories are in analysis/histories.csv.gz. The selected convergence curve compares each checkpoint with generation 200 for the same population. The results directory holds the first selection. Use the final directory for simulations. In final/screening.csv, a command_id identifies a single CSV in final/commands. Never transfer an ID between campaigns without checking the actual offsets. The final/strategies.csv table gives all sweep settings and references. Join with final/turbines.csv by command_id. The final rows in final/convergence.csv record the last grid check for each strategy. Pilot stages in final/pilot.csv are suggestions only.

The script draws three figures. Chapter5_spectrum.png shows the Model D curves as tables of predicted values for all eight cases. The outlined columns identify S1–S4. The figure `power_fatigue_spectrum.png` shows the shape of the curves for 1T and 5S. The plots in search_convergence.png compare the search algorithms. Small apparent gains above 100% arise because the archived Pmax reference is held fixed and was itself found by numerical search.
