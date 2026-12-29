from verify_baseline import *
import csv,yaml
base=p.parent/'1229_s2_transport_smoke'
a,b=[yaml.safe_load((k/'part/params/stage.yaml').read_text()) for k in [base,p]]
print('changed params',[(k,str(a.get(k))[:35],str(b.get(k))[:35]) for k in set(a)|set(b) if a.get(k)!=b.get(k)])
for sub,start,end in [('part',1,10),('cont',11,20),('recover',21,150),('recoverTail',151,200)]:
 for rank in range(4):
  f=p/sub/(f'rank{rank}' if rank else '')
  other=base/f.relative_to(p)
  assert (f/'params/sequences.json').read_bytes()==(other/'params/sequences.json').read_bytes()
  m=[json.loads(s) for s in (f/'metrics.jsonl').read_text().splitlines()]
  assert [v['update'] for v in m]==list(range(start,end+1))
  assert all(np.isfinite(list(v.values())).all() for v in m)
  assert not any(v.get('sync',0)>1e-6 for v in m)
  assert (f/'phase.f32').stat().st_size==len(m)*32*1024*13*4
 for n in range(start+9,end+1,10):assert (p/sub/f'update_{n}.pt').is_file()
print('verified rank logs and checkpoint files')
for run in [base,p]:
 m=list(csv.DictReader(open(run/'learning.csv')))
 assert len(m)==200
 for i,j in [(0,10),(150,200)]:
  print(run.name,j,*[f'{k}={np.mean([float(r[k]) for r in m[i:j]]):.5f}'for k in ['positive','cost','approx_kl','explained','entropy','value_function','ga','gc','clip_fraction']])
for k in ['raw','high']:
 for n in (0,10,20,50,100,150,200):
  r=json.load(open(p/f'{k}{n}/grasp.json')); print(k,n,r['lift'],r.get('clean',r['held']))
