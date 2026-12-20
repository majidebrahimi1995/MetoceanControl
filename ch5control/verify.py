"""Re-evaluate full, edited or rounded command CSVs with scalar PyWake and both models."""
import argparse
import os
from pathlib import Path
import sys
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from optimize import Farm, cases, describe, check_parity, MODELS


def verify(path, tau):
    if not np.isfinite(tau) or tau < 1:
        raise ValueError('tau must be finite and at least 1')
    cols=['case','farm','turbine','yaw_deg','pitch_offset_deg']
    frame=pd.read_csv(path,float_precision='round_trip')
    if (frame.empty or not set(cols).issubset(frame) or frame[cols].isna().any().any()
            or not set(frame.case).issubset(cases())):
        raise ValueError('Expected valid case IDs and columns '+', '.join(cols))
    rows,details=[],[]
    for key,grp in frame.groupby('case',sort=False):
        f=Farm(key)
        check_parity(f)
        g=grp.sort_values('turbine')
        if (not np.array_equal(g.turbine,np.arange(1,f.n+1)) or not (g.farm == f.case.farm).all()):
            raise ValueError(f'{key} requires the right farm and each turbine exactly once')
        cmd=np.r_[g.yaw_deg,g.pitch_offset_deg]
        row,t=describe(f,'replay',cmd,tau,'input_csv')
        rows.append(row)
        details.append(t)
    return pd.DataFrame(rows),pd.concat(details,ignore_index=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--tau',type=float,default=1.025)
    parser.add_argument('--model',choices=MODELS,default='D',help='Model used for the pass/fail exit status')
    parser.add_argument('--out',type=Path,help='Optional new directory for the two full replay tables')
    args=parser.parse_args()
    s,t=verify(args.csv,args.tau)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        s.to_csv(args.out/'summary.csv',index=False)
        t.to_csv(args.out/'turbines.csv',index=False)
    print(s[['case','power_MW','domain_ok','A_max_ratio','D_max_ratio','A_pass','D_pass']].to_string(index=False,float_format=lambda x:f'{x:.10f}'))
    if not s[args.model+'_pass'].all():
        raise SystemExit(f'One or more commands failed model {args.model} or the domain check.')


if __name__=='__main__':
    main()
