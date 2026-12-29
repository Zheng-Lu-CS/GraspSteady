from verify_baseline import *
import csv,yaml
o=p.parent/'1229_s2_nominal_com_smoke'
c=p.parent/'1229_s2_jitter_c_smoke'
rows=[]
for root in (p,c):
 weight=0 if root==p else .0031699
 tag='B' if root==p else 'C'
 for stage,start,end in [('part',1,10),('cont',11,20),('recover',21,150),('recoverTail',151,200)]:
  prefix=root/stage
  data=[]
  for i in range(4):
   f=prefix/('rank'+str(i) if i else '')
   if not (f/'metrics.jsonl').exists():break
   actual=yaml.safe_load((f/'params/stage.yaml').read_text())
   assert actual['independent_finger_filter'] and actual['nominal_object_com'] and actual['transport'].get('jitter_weight',0)==weight
   assert (o/f.relative_to(root)/'params/sequences.json').read_bytes()==(f/'params/sequences.json').read_bytes()
   m=[json.loads(line) for line in open(f/'metrics.jsonl') if line.endswith('\n')]
   assert [v['update'] for v in m]==list(range(start,start+len(m))) and len(m)<=end-start+1
   assert all(np.isfinite(list(v.values())).all() and v['reset_error']<1e-5 and v['penalty_error']<1e-5 and v.get('sync',0)<1e-6 for v in m)
   data.append(m)
  if len(data)!=4:break
  for z in zip(*data):
   r=dict(arm=tag,update=z[0]['update'])
   for key in ['positive','cost','jitter','penalty','approx_kl','value_function','explained','entropy','ga','gc','clip_fraction','gae1','gae3','reset_error','penalty_error','sync']:
    r[key]=np.mean([v.get(key,0) for v in z])
   rows.append(r)
  if len(data[0])==end-start+1 and (prefix/f'update_{end}.pt').exists():
   assert all((prefix/f'update_{n}.pt').is_file() for n in range(start+9,end+1,10))
 for l,h in [(1,10),(11,20),(21,50),(51,100),(101,150),(151,200)]:
  g=[v for v in rows if v['arm']==tag and l<=v['update']<=h]
  if g:print(tag,l,g[-1]['update'],np.round([np.mean([v[k] for v in g]) for k in ('positive','cost','jitter','penalty','approx_kl','explained')],5))
if rows:
 with open(p/'learning_check.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
