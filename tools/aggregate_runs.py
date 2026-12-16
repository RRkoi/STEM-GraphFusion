"""Aggregate newly trained output metrics with equal FOV weights."""
import argparse,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--work-dir',required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--output',required=True);a=p.parse_args()
r=Path(a.work_dir)/'runs'/f'seed{a.seed}';out={}
for method in ['image','sgf']:
 rows=[]
 for f in sorted(r.glob(f'*/{method}/metrics.json')):
  t=json.loads(f.read_text());rows.append({'fov':f.parents[1].name,'rmse':t['test']['vector_rmse'],'angle':t['test']['angle_degrees']['mean']})
 if rows:out[method]={'n_fov':len(rows),'median_rmse':statistics.median(x['rmse'] for x in rows),'mean_rmse':statistics.mean(x['rmse'] for x in rows),'mean_angle':statistics.mean(x['angle'] for x in rows),'rows':rows}
f=Path(a.output)
if f.exists():raise FileExistsError(f)
f.write_text(json.dumps({'seed':a.seed,'results':out,'scope':'new runs only; check n_fov before claiming complete core-method coverage'},indent=2));print(f)
