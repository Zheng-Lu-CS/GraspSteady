import os, subprocess, time, json, statistics as st
from pathlib import Path
import numpy as np
O=Path(os.environ["O"])
train=O/'train'
cards=int(Path('cards').read_text())
files=[(train if not i else train/f'rank{i}')/'metrics.jsonl' for i in range(cards)]
def save(file,data):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(file)
def get(f):
    return [json.loads(x) for x in f.read_text().splitlines(keepends=True) if x.endswith('\n')] if f.exists() else []
evaluations={}
proc=None
targets=list(range(350,1201,50))
start=time.time()
last=0
while True:
    try:
        datasets=[get(f) for f in files]
        n=min(map(len,datasets))
        if n>last:
            with (O/'history.jsonl').open('a') as fp:
                for i in range(last,n):
                    rows=[v[i] for v in datasets]
                    assert all(r['update']==i+301 for r in rows)
                    row={k:(max if k in ('omega','ts') else st.mean)(r[k] for r in rows) for k in rows[0]}
                    fp.write(json.dumps(row,allow_nan=False)+'\n')
            last=n
        status=dict(cards=cards,updates=n+300,goal=1200,ts=time.time(),evaluations=evaluations)
        if n:
            status['latest']={k:v for k,v in row.items() if 'latent_dim_' not in k}
            status['age_s']=time.time()-row['ts']
        if n>=2:
            count=min(20,n-1)
            sec=(datasets[0][n-1]['ts']-datasets[0][n-count-1]['ts'])/count
            status.update(seconds_per_update=sec,eta_hours=sec*(900-n)/3600)
        finished=Path('train.exit').exists()
        status['state']=('completed' if n==900 and Path('train.exit').read_text().strip()=='0' else 'failed') if finished else ('stalled' if status.get('age_s',time.time()-start)>600 else ('training' if n else 'starting'))
        if n==300 and not Path('continue_600').exists() and not finished:
            status['state']='review600'
        if proc and proc.poll()!=None:
            result=O/name/'grasp.json'
            if proc.returncode==0 and result.exists():
                info=json.loads(result.read_text())
                assert info['update']==target
                with np.load(O/name/'results.npz') as test,np.load(O.parent/'1228_f1_joint_formal/check20/results.npz') as base:
                    info['initial_max_delta']=float(np.max(abs(test['initial']-base['initial'])))
                info['same_tasks']=(O/name/'params/sequences.json').read_bytes()==(O.parent/'1228_f1_joint_formal/check20/params/sequences.json').read_bytes()
                evaluations[target]=info
            else:
                evaluations[target]=dict(error=proc.returncode,log=name+'.log')
            proc=None
            save(O/'evaluations.json',evaluations)
        for target_n in targets:
            model=train/f'update_{target_n}.pt'
            if not proc and target_n not in evaluations and model.exists():
                target=target_n
                name=f'eval_{target}'
                proc=subprocess.Popen(['bash','eval.sh',str(model),name])
                break
        if proc:status['evaluating']=target
        save(O/'status.json',status)
        if finished and not proc and (len(evaluations)==len(targets) or status['state']=='failed'):break
    except Exception:
        import traceback
        traceback.print_exc()
    time.sleep(8)
