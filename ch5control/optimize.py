"""Chapter 5. Maximize PyWake rotor power under turbine-level DEL constraints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from importlib.metadata import version

for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from farm import Farm, cases, match, MODELS, CHANNELS, check_assets
from search import Search, limits


def check_parity(f):
    """Match saved model predictions without using controlled FAST.Farm outputs."""
    y = pd.read_csv(HERE / 'checks/pmax_changes.csv')
    y = y.loc[y.MetoceanCase == f.key].sort_values('Turbine')
    if f.key in ('3T','3S'):
        if not y.empty:
            raise ValueError('Unexpected C3 response reference')
        return False
    if not np.array_equal(y.Turbine,np.arange(1,f.n+1)):
        raise ValueError('Mismatched Pmax parity turbines')
    for m in MODELS:
        expected = y[[ch+'_'+m for ch in ('TB','BR','YB','FT')]].to_numpy()
        match(100*(f.refs[m]['ratios'][1]-1), expected, 'Archived Pmax DEL changes '+m, 1.e-6)
    return True


def describe(f, stage, x, tau, source):
    batch = f.evaluate(x)
    r = f.replay(x, batch)
    power = float(r['power'][0])
    greedy, pmax = f.refs['power']
    row = dict(case=f.key, farm=f.case.farm, selection=stage, source=source,
               power_MW=power, gain_vs_greedy_pct=100*(power/greedy-1),
               loss_vs_archived_pmax_pct=100*(1-power/pmax),
               tau=tau, domain_ok=not bool(r['clipped'][0]))
    t = pd.DataFrame(dict(case=f.key, farm=f.case.farm, selection=stage,
                          turbine=np.arange(1, f.n+1), yaw_deg=x[:f.n],
                          pitch_offset_deg=x[f.n:], ws_eff_mps=r['u'][0],
                          ti_eff_pct=r['ti'][0], power_MW=r['pw'][0]))
    for m in MODELS:
        ratios = r[m]['ratios'][0]
        worst = float(ratios.max())
        idx, k = np.unravel_index(ratios.argmax(), ratios.shape)
        row[m+'_max_ratio'] = worst
        row[m+'_max_change_pct'] = 100*(worst-1)
        row[m+'_limiting_turbine'] = int(idx+1)
        row[m+'_limiting_channel'] = CHANNELS[k]
        row[m+'_over_limit'] = int((ratios>tau).sum())
        row[m+'_pass'] = bool(worst <= tau and row['domain_ok'])
        for j,c in enumerate(CHANNELS):
            t[m+'_'+c+'_ratio'] = ratios[:,j]
            t[m+'_'+c+'_change_pct'] = 100*(ratios[:,j]-1)
    t['D_adjusted_ws_mps'] = r['D']['U_adjusted'][0]
    t['D_adjusted_ti_pct'] = r['D']['TI_adjusted'][0]
    lines = r['D']['lines'][0]
    t['greedy_governing_line'] = f.loads.g.argmax(axis=1)+1
    t['D_governing_line'] = lines.argmax(axis=1)+1
    for j in range(3):
        t[f'F{j+1}_greedy_DEL'] = f.loads.g[:,j]
        t[f'D_F{j+1}_DEL'] = lines[:,j]
        t[f'D_F{j+1}_change_pct'] = 100*(lines[:,j]/f.loads.g[:,j]-1.)
    return row,t


def solve(job):
    key, tau, seeds, generations, popsize, check_only, decimals = job
    start = time.monotonic()
    f = Farm(key)
    has_contrast = check_parity(f)
    search = Search(f, tau, decimals)
    commands = [('Greedy',f.zero,'baseline'), ('Pmax',f.pmax,'archived_joint')]
    if not check_only:
        best = search.run(seeds, generations, popsize)
        commands.extend((m,best[m][1],best[m][2]) for m in MODELS)
    rows, tables = [], []
    for mode,x,stage in commands:
        row,t = describe(f,mode,x,tau,stage)
        row['archived_DEL_parity_checked'] = has_contrast
        row['proposals'] = search.evals
        row['out_of_domain'] = search.outside
        if mode in MODELS:
            match(row['power_MW'],best[mode][0], 'Winning power replay')
            if not row[mode+'_pass']:
                raise RuntimeError(f'{key}: {mode} winner failed scalar replay')
            if any(q[mode+'_pass'] and q['power_MW'] > row['power_MW']+1e-8 for q in rows):
                raise RuntimeError('A better feasible reference was lost')
        rows.append(row)
        tables.append(t)
    for m in (() if check_only else MODELS):
        chosen = next(row for row in rows if row['selection']==m)
        if any(q[m+'_pass'] and q['power_MW'] > chosen['power_MW']+1e-8 for q in rows):
            raise RuntimeError('Inconsistent comparison across models')
    print(f"{key} | {search.evals} proposals | " +
          " | ".join(f"{r['selection']} {r['power_MW']:.5f} MW" for r in rows) +
          f" | {time.monotonic()-start:.1f} s", flush=True)
    return rows,pd.concat(tables, ignore_index=True),search.history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+',choices=list(cases()),default=list(cases()))
    parser.add_argument('--tau',type=float,default=1.025,help='Greedy-relative upper ratio for each turbine and channel')
    parser.add_argument('--workers',type=int,default=1,help='Concurrent farm conditions')
    parser.add_argument('--seeds',type=int,nargs='+',default=[1103,2207])
    parser.add_argument('--generations',type=int,default=60)
    parser.add_argument('--popsize',type=int,default=5,help='Population per decision variable')
    parser.add_argument('--decimals',type=int,choices=range(2,11),default=None,
                        help='Round both offsets in degrees before each model evaluation')
    parser.add_argument('--check-only',action='store_true',help='Replay Greedy and archived Pmax, with no new search')
    parser.add_argument('--out',type=Path,required=True,help='New or empty destination')
    args=parser.parse_args()
    if (args.workers<=0 or args.generations<1 or args.popsize<1 or not np.isfinite(args.tau)
            or args.tau < 1 or len(set(args.cases)) != len(args.cases)
            or len(set(args.seeds)) != len(args.seeds) or not all(0<=s<2**32 for s in args.seeds)):
        parser.error('Invalid bounds, workers, generation count, population, or duplicate cases/seeds')
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        parser.error(f'{out} is not empty. Use a fresh output directory.')
    asset_id=check_assets()
    jobs = [(key,args.tau,args.seeds,args.generations,args.popsize,args.check_only,args.decimals) for key in args.cases]
    if args.workers==1:
        results=list(map(solve,jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs))) as pool:
            results=list(pool.map(solve,jobs))
    summary=pd.DataFrame([r for rows,_,_ in results for r in rows])
    turbines=pd.concat([t for _,t,_ in results],ignore_index=True)
    history=pd.DataFrame([r for _,_,trace in results for r in trace])
    summary.to_csv(out/'summary.csv',index=False)
    turbines.to_csv(out/'turbines.csv',index=False)
    history.to_csv(out/'search_trace.csv',index=False)
    if not args.check_only:
        for mode in MODELS:
            keep = turbines.selection==mode
            turbines.loc[keep,['case','farm','turbine','yaw_deg','pitch_offset_deg']].to_csv(
                out/f'setpoints_{mode}.csv', index=False)
    if not args.check_only:
        idx=summary.set_index(['case','selection'])
        comparisons=[]
        for key in args.cases:
            a,d=idx.loc[(key,'A')],idx.loc[(key,'D')]
            p=idx.loc[(key,'Pmax')]
            subset=turbines.loc[(turbines.case==key)&(turbines.selection=='D')]
            individual=subset[['D_F1_change_pct','D_F2_change_pct','D_F3_change_pct']].to_numpy()
            comparisons.append(dict(case=key, Greedy_MW=idx.loc[(key,'Greedy'),'power_MW'],
                archived_Pmax_MW=p.power_MW, A_selected_MW=a.power_MW, D_selected_MW=d.power_MW,
                D_retained_pct=100*d.power_MW/p.power_MW, D_gain_vs_greedy_pct=d.gain_vs_greedy_pct,
                A_worst_pct_at_A=a.A_max_change_pct, D_worst_pct_at_A=a.D_max_change_pct,
                A_worst_pct_at_D=d.A_max_change_pct, D_worst_pct_at_D=d.D_max_change_pct,
                D_worst_pct_at_Pmax=p.D_max_change_pct, D_selected_limit_channel=d.D_limiting_channel,
                D_selected_limit_turbine=d.D_limiting_turbine, D_max_individual_line_change_pct=individual.max()))
        pd.DataFrame(comparisons).to_csv(out/'comparison.csv',index=False)
    details = dict(completed=True, mode='check' if args.check_only else 'optimize',
                   objective='sum of PyWake rotor power in MW', models=list(MODELS),
                   tau=args.tau, cases=args.cases, seeds=args.seeds, generations=args.generations,
                   popsize=args.popsize, decimals=args.decimals, workers=args.workers, assets_sha256=asset_id,
                   command_units='degrees', TI_units='percent', python=sys.version.split()[0],
                   packages={p:version(p) for p in ['py_wake','numpy','scipy','pandas','xarray','h5py']},
                   note='Predictions only. No controlled FAST.Farm simulation was run.')
    (out/'run.json').write_text(json.dumps(details,indent=2)+'\n',encoding='utf-8')
    print('Completed',out.resolve(),flush=True)


if __name__=='__main__':
    main()
