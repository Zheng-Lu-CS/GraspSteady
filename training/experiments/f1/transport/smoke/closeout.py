from score import *
import csv
p=out
def d(name,file='teacher_summary'):
 return dict(np.load(p/name/(file+'.npz')))
def ret(x,s):
 return x['net'][:,s:]@(.99**np.arange(266-s))/30
def contrast(a,b,start):
 assert np.allclose(a['initial'],b['initial'],atol=1e-6,rtol=0)
 delta=ret(a,start)-ret(b,start)
 sel=a['clean']&~b['clean']
 return dict(total=int(sel.sum()),wrong=int((sel&(delta<=0)).sum()),cases=' '.join(map(str,np.flatnonzero(sel&(delta<=0)))),avg=float(delta[sel].mean()) if sel.any() else None,other_held=int(b['clean'].sum()))
rows=[]
for n in [0,200]:
 a=d('cal0' if not n else 'cf_teacher')
 for mode,start in [('open',0),('drop116',116),('drop236',236),('squeeze',80),('freeze',80)]:
    b=d(('cf_' if n else '')+mode,mode+'_summary')
    row=contrast(a,b,start);print(n,mode,row)
    rows.append(dict(n=n,mode=mode,**row))
    if mode=='squeeze':
        for ix in sorted(set([14,70]+[int(z) for z in row['cases'].split()])):
            print('squeeze',ix,[(bool(r['clean'][ix]),round(float(ret(r,80)[ix]),4),round(float(r['peak'][ix])*1000,1)) for r in (a,b)])
def save(name,rows):
 with (p/name).open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
save('counterfactual.csv',rows)
rows=[]
for key in ('low','hard'):
 for n in [0,200]:
    x=d(key+str(n))
    if n==0:x['qdiff']=d(key+'0r')['qdiff']
    for j in range(5):
        sel=np.arange(j,1280,5)
        ok=sel[x['clean'][sel]]
        rows.append(dict(group=key,n=n,motion=j,lift=x['lift'][sel].sum(),held=x['held'][sel].sum(),effective=len(ok),
                         lost_after_lift=int((x['lift'][sel]&~x['held'][sel]).sum()),drift_mm=1000*x['dist'][ok].mean(),
                         deg=np.rad2deg(x['angle'][ok].mean()),q_second_delta=x['qdiff'][sel].mean(),cost=x['load'][sel].mean(),lock=x['lock'][sel].mean()))
save('by_motion.csv',rows)
