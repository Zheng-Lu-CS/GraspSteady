import json,sys
from pathlib import Path
import numpy as np
for p in map(Path,sys.argv[1:]):
 print(p.name)
 n=0
 for stage in ['part','cont','recover','recoverTail']:
  f=p/stage/'metrics.jsonl'
  if f.exists():
   rows=[json.loads(l) for l in open(f) if l.endswith('\n')]
   if rows:n=rows[-1]['update'];tail=rows[-10:]
 if n:print(n,*[str(k)+'='+str(round(np.mean([v[k] for v in tail]),5)) for k in ['seconds','positive','cost','jitter','penalty','approx_kl','explained']])
 for path in sorted(p.glob('*/grasp.json')):
  row=json.load(open(path));print(path.parent.name,row['lift'],row.get('clean',row['held']),row.get('deep',''))
