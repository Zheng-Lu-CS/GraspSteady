import os,json,datetime
from pathlib import Path
p=Path(os.environ['O'])
s=json.loads((p/'status.json').read_text())
print(datetime.datetime.fromtimestamp(s['ts']),s['state'],s['updates'],'/ 1200',s['cards'],'GPUs')
for k in ['seconds_per_update','eta_hours','age_s','evaluating']:
 if k in s:print(k,round(s[k],3))
row=s.get('latest',{})
for k in ['reward','approx_kl','value_function','clip_fraction','sonic/reconstruction','sonic/policy_encoder_grad_norm','omega','omega50','action_clip']:
 if k in row:print(k,'%.6g'%row[k])
for k,v in s['evaluations'].items():print(k,v)
