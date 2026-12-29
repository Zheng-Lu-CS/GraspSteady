import json,os,time
from pathlib import Path
p=Path(os.environ['M']);print(time.strftime('%T'))
for name in ['part','cont','recover','recoverTail']:
 f=p/name/'metrics.jsonl'
 if f.exists():
  a=[json.loads(l) for l in open(f) if l.endswith('\n')]
  if a:
   print(name,len(a),a[-1]['update'],[round(sum(i[k] for i in a[-10:])/len(a[-10:]),5)for k in ('seconds','positive','cost','explained','approx_kl')])
 elif (p/name).exists():print(name,'starting')
for f in sorted(p.glob("gate*.json")):print(f.stem,json.load(open(f))['pause'])
for f in Path('.').glob('*.exit'):
 if f.read_text().strip()!='0' or f.stem in ['checks','large','control']:print(f.name,f.read_text().strip())
