from verify_baseline import *
import csv
def get(k):
 ds=[]
 for i in '01':
  path=p/(k+i)
  a=dict(np.load(path/'teacher_summary.npz'))
  ds.append({key:a[key] for key in ('net','clean','held','lift','deep','peak','clip','lock')})
 return {key:np.concatenate([d[key] for d in ds]) for key in ds[0]}
a=get('b')
rows=[]
for k in ['b','old','new50_','new100_','new150_','new200_','newhold']:
 if not all((p/(k+i)/'teacher_summary.npz').exists() for i in '01'):continue
 b=get(k);r=(b['net']-a['net'])@(.99**np.arange(266))/30
 lost=a['clean']&~b['clean'];inv=lost&(r>0)
 slots=b['deep'].reshape(2,256,5).sum((0,2))
 print(k,int(b['held'].sum()),int((b['held']&~b['clean']).sum()),lost.sum(),inv.sum(),(inv&(b['deep']>0)).sum(),int(b['deep'].sum()),[(int(j),int(slots[j])) for j in np.argsort(-slots)[:4]])
 for j in np.flatnonzero((b['deep']>0)|inv):
  rows.append(dict(model=k,slot=int(j%1280),seed=731+5000*int(j//1280),frames=int(b['deep'][j]),peak_mm=round(float(b['peak'][j])*1000,3),held=int(b['held'][j]),clean=int(b['clean'][j]),delta=float(r[j]),inverted=int(inv[j])))
with open(p/'risk.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
