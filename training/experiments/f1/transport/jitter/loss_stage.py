from verify_baseline import *
import csv
c=p.parent/'1229_s2_jitter_c_smoke'
rows=[]
for level,key in [('high','high200_'),('low','low')]:
 if not all((r/(key+i)/'grasp.json').exists() for r in (p,c) for i in '01'):continue
 def get(root):
  v=[dict(np.load(root/(key+i)/'teacher_summary.npz')) for i in '01']
  return {k:np.concatenate([d[k] for d in v]) for k in ['clean','lift','held']}
 b=get(p);z=get(c)
 for before,after,tag in [(b,z,'lost'),(z,b,'gain')]:
  mask=before['clean']&~after['clean']
  rows.append(dict(group=level,change=tag,total=mask.sum(),no_lift=(mask&~after['lift']).sum(),lift_no_hold=(mask&after['lift']&~after['held']).sum(),lift_hold_deep=(mask&after['lift']&after['held']).sum()))
  print(rows[-1])
with open(p/'loss_stage.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
