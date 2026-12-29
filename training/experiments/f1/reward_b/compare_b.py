"""Pair Reward B and archived RSI98 with identical evaluation instrumentation."""
from pathlib import Path
import json, os, time, subprocess, numpy as np
out=Path(os.environ['O'])
control=out.parent/'1228_f1_rsi98_smoke'
pairs={}
for n in range(50,301,50):
    baseline='rsi_'+str(n)
    current='eval_'+str(n)
    old=control/current
    if not (out/baseline/'grasp.json').exists():
        subprocess.run(['bash','eval.sh',str(control/f'train/update_{n}.pt'),baseline],check=True)
    while not Path(current+'.exit').exists():
        if (Path('train.exit').exists() and Path('train.exit').read_text().strip()!='0') or not Path('/proc/'+Path('watch.pid').read_text().strip()).exists():
            raise RuntimeError('Training or evaluation monitor exited')
        time.sleep(10)
    assert Path(current+'.exit').read_text().strip()=='0'
    dirs=[old,out/baseline,out/current]
    assert len({(p/'params/sequences.json').read_bytes() for p in dirs})==1
    metrics=[json.loads((p/'grasp.json').read_text()) for p in dirs]
    assert all(x['n']==256 and x['update']==n for x in metrics)
    states=[np.load(p/'results.npz') for p in dirs]
    delta=max(float(np.abs(x['initial']-states[0]['initial']).max()) for x in states)
    assert delta<1e-5
    oldheld,a,b=[x['held'] for x in states]
    row=dict(update=n,archived=metrics[0],rsi=metrics[1],reward_b=metrics[2],
        initial_delta=delta,lost=int((a&~b).sum()),gained=int((~a&b).sum()),
        repeated_changes=int((a!=oldheld).sum()))
    pairs[n]=row
    temp=out/'pairs.tmp'
    temp.write_text(json.dumps(pairs,indent=2))
    temp.replace(out/'pairs.json')
    print(n,metrics[0]['held'],metrics[1]['held'],metrics[2]['held'],row['lost'],row['gained'],flush=True)
