"""Fixed deterministic F0 evaluations, one ordinary and one fully masked transport."""
import os,json,sys,subprocess,time,concurrent.futures
from pathlib import Path
import numpy as np
p=Path(os.environ['M'])
def job(gpu,kind,n,ckpt,suffix=''):
 name=kind+str(n)+suffix
 f=p/name/'grasp.json'
 if not f.exists():
    seq='eval256.json' if kind=='raw' else os.environ['A']+'/manifest.json'
    with open(name+'.log','x') as log:
        subprocess.run(['bash','fixed.sh',str(gpu),name,str(ckpt),seq],stdout=log,stderr=log,check=True)
 x=json.loads(f.read_text())
 assert x['update']==n
 d='results.npz' if kind=='raw' else 'teacher_summary.npz'
 b=p/(kind+'0')
 assert (p/name/'params/sequences.json').read_bytes()==(b/'params/sequences.json').read_bytes()
 assert np.allclose(np.load(p/name/d)['initial'],np.load(b/d)['initial'],atol=1e-6,rtol=0)
 print(name,x,flush=True)
 return x
def pair(n,ckpt,suf=''):
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
    jobs=[pool.submit(job,i,k,n,ckpt,suf) for i,k in enumerate(['raw','high'])]
    a,b=[j.result() for j in jobs]
    return np.array([a['held']/256,b['clean']/155,b['lift']/155,a['lift']/256])
def check(n,ckpt):
 baseline=[json.loads((p/(k+'0')/'grasp.json').read_text()) for k in ('raw','high')]
 a,b=baseline
 base=np.array([a['held']/256,b['clean']/155,b['lift']/155,a['lift']/256])
 values=[pair(n,ckpt)]
 if ((base-values[0])>=.05).any():
    for j in [1,2]: values.append(pair(n,ckpt,'r'+str(j)))
 delta=np.mean(values,axis=0)-base
 status=dict(update=n,metrics=np.array(values).tolist(),delta=delta.tolist(),pause=bool((delta<=-.05).any()))
 tmp=p/f'gate{n}.tmp'; tmp.write_text(json.dumps(status));tmp.replace(p/f'gate{n}.json')
 print(status,flush=True)
 if status['pause']:sys.exit(3)
for n in map(int,sys.argv[2:]):
 ckpt=p/sys.argv[1]/f'update_{n}.pt'
 while not ckpt.exists():
    if Path(sys.argv[1]+'.exit').exists():raise RuntimeError('missing checkpoint')
    time.sleep(6)
 check(n,ckpt)
