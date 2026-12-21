# Chapter 5 optimizer

For the two-stage 72-slot sensitivity study and the 1,216-setting sweep, see [SWEEP72.md](SWEEP72.md).

For the four strategies, tuning and 16-slot launcher, see [S1–S4](STRATEGIES.md). The instructions below cover the original single-cap runner.

The search selects one static farm command for each metocean condition. It evaluates all commands with the selected job 674612 PyWake model. It uses no live connection to FAST.Farm. The model weights stay frozen throughout the search.

## Running the optimizer

Run these commands from the repository root. Each output directory must be new or empty.

```bash
# Reproduce the baseline and archived power-only settings on all eight cases
python ch5control/optimize.py --check-only --workers 4 --out results/ch5_check

# Run both selections on a common pool of commands
python ch5control/optimize.py --workers 4 --tau 1.025 --out results/ch5_full

# Apply two-decimal command precision before each physics and load calculation
python ch5control/optimize.py --workers 4 --decimals 2 --tau 1.025 --out results/ch5_grid

# Recheck an exported or edited command file using a scalar PyWake replay
python ch5control/verify.py results/ch5_grid/setpoints_D.csv --model D --tau 1.025
```

Use `--cases 1T 5S` to select particular cases. The case suffix T denotes the 11-turbine Tampen layout and S the 12-turbine Staggered layout. On the existing cluster, `qsub ch5control/run.sge` runs the full-precision search with eight slots. The script uses the previous pywake-hgb180 interpreter and meccsys1.q. Override the interpreter via `qsub -v PYTHON=/absolute/path/to/python ch5control/run.sge`. The SGE script was syntax-checked locally. No cluster job was submitted.

## Decision rule

For each candidate, maximize total PyWake rotor power in MW subject to every predicted turbine and channel DEL divided by its same-case Greedy reference being at most tau. The default 1.025 is the Chapter 4 study tolerance. A candidate exceeding any one limit is ineligible for that model. A and D select independently. All turbines allow yaw from −20 to +20 degrees and a pitch offset from 0 to 3 degrees.

- A uses the original four-output network with the two sea anchors. The larger farms use those same anchor seas.
- D uses the frozen structural response fits and a calibrated two-turbine inflow change for the refitted three-line response. It reconstructs the three individual fairlead DELs before taking the maximum. Greedy tower-base and three-line reference DELs are compulsory. The code never switches to a reduced predictor.
- The four channels are tower base (TB), blade root (BR), tower top at the yaw bearing (TT) and maximum fairlead (FTmax). For FTmax the ratio is max of the three predicted line means divided by max of the three Greedy line means. The constraint does not bound each individual line relative to itself. For instance, in the full-precision 5S selection, turbine 7 has a predicted drop of 2.41% in FTmax while line 3 increases by 14.63% relative to its own baseline.
- PyWake power is shared and remains unchanged. Model D uses adjusted speed and TI only in the line calculation. The GPR is absent from both selections. The original source branch retains older research code for reproducibility.

The search includes Greedy, the archived yaw–pitch power optimum and a 101-point path between them. For each of seeds 1103 and 2207, a differential evolution search guided by A and another guided by D propose candidates from matched initial populations. Defaults are 60 generations and five population members per decision variable. Five levels of local yaw–pitch refinement follow. Every proposal competes under both models, including those proposed during refinement. Feasible points rank by power. Infeasible points rank by their worst violation. Network input clipping disqualifies a proposal for both models. Greedy ensures feasibility for tau at least 1. These are best-found commands. Small negative losses relative to archived Pmax can occur if refinement finds marginally higher power.

## Data and verification

The bundled files retain the exact farm coordinates and flow-to angles. TI is in percent. PyWake wind-from is (270 − flow-to) modulo 360 degrees. The fitted network uses its archived heading. The directional response uses the negative nominal MoorDyn rotation modulo 360 with anchor-to-tower directions 0, 240 and 120 degrees. For 1T the two input headings are 76.2 and 283.83 degrees. Confirm line IDs and nominal rotations against the actual executed decks before interpreting line-specific changes.

- `data/greedy.csv` holds 92 matched reference turbine states. Greedy tower-base and line DELs use the archived five-seed FAST.Farm summaries in their original units. The other features are the matched PyWake state, nominal geometry and metocean data.
- `data/pairs.csv` holds the two-turbine table. `data/frozen.npz` contains the network arrays. The fit JSON files contain the frozen Chapter 5 coefficients from the five-turbine campaign.
- `checks/pmax.csv` holds the archived PyWake commands, inflow and power for all eight cases. `checks/pmax_changes.csv` holds model predictions for the 69 original comparisons. These are replay checks. Controlled FAST.Farm outputs from the larger farms are never supplied to the optimizer.
- Case 3T repeats Greedy. The archived controlled FAST.Farm output for 3S duplicated Greedy despite requested yaw changes. Both C3 conditions are available for prediction. They are excluded from the six-case control-response comparison. Resolve the 3S controller records before using that run for validation.
- `assets.sha256` verifies the source tables, fitted parameters and checks. Text file line endings are normalized to LF for hashing. The program checks the calibrated wind speed, TI, power and Greedy identity before searching. All winning commands are replayed with the original scalar PyWake implementation.

## Reading the results

`comparison.csv` shows power and maximum DEL changes for each selection under both models. For example, D_worst_pct_at_A evaluates the command selected by A using D. `summary.csv` reports the limiting turbine and channel, feasibility and reference power. Equal maxima return the first index. `turbines.csv` gives the individual channel ratios, three reconstructed line DELs, changes in percent and governing line. `search_trace.csv` counts proposals, including repeats. `run.json` records settings, dependencies and the asset identifier.

Use the saved full-precision CSV directly or run the search at the required command precision. The verifier accepts one complete row per turbine and case, with case, farm, turbine, yaw_deg and pitch_offset_deg. It reports both models and exits with a failure if its requested model rejects any case. It can write the replay with `--out NEW_DIRECTORY`.

All results here are simulated model predictions. The next comparison requires paired FAST.Farm runs of the distinct A and D commands with the same wind and wave seeds, before any further fitting. A close predicted margin does not establish physical protection.
