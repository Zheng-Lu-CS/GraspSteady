import json,os,subprocess,time
from pathlib import Path
import numpy as np
root=Path(os.environ['O'])
a=root.parent/'1228_f1_joint_formal'
out={}
for n in range(50,301,50):
    name=f'eval_{n}'
    while not Path(name+'.exit').exists():
        if Path('train.exit').exists() and Path('train.exit').read_text().strip()!='0':raise RuntimeError('train failed')
        if not Path('watch.pid').exists() or not Path('/proc/'+Path('watch.pid').read_text().strip()).exists():raise RuntimeError('watch exited')
        time.sleep(10)
    assert Path(name+'.exit').read_text().strip()=='0'
    baseline=f'A_{n}'
    if not (root/baseline/'grasp.json').is_file():
        subprocess.run(['bash','eval.sh',str(a/f'train/update_{n}.pt'),baseline],check=True)
    p,q=root/baseline,root/name
    assert (p/'params/sequences.json').read_bytes()==(q/'params/sequences.json').read_bytes()==(a/'check20/params/sequences.json').read_bytes()
    x,y=[np.load(z/'results.npz') for z in (p,q)]
    delta=float(np.abs(x['initial']-y['initial']).max())
    assert delta<1e-5
    pair=dict(A=json.loads((p/'grasp.json').read_text()),B=json.loads((q/'grasp.json').read_text()),lost=int((x['held']&~y['held']).sum()),gained=int((~x['held']&y['held']).sum()),initial_max_delta=delta)
    assert pair['A']['update']==pair['B']['update']==n
    out[n]=pair
    print(n,pair,flush=True)
    tmp=root/'pairs.tmp'
    tmp.write_text(json.dumps(out,indent=2))
    tmp.replace(root/'pairs.json')
