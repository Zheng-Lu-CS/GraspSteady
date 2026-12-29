from makepool import *
import collections
rows={a[0]:a for a in map(json.loads,open(out/'geometry.jsonl'))}
assert len(rows)==2954
bad=[i for i,row in rows.items() if row[1] is None]
if bad:
 print('repair',len(bad),flush=True)
 with Pool(12) as pool,open(out/'geometry.jsonl','a') as f:
  for row in pool.imap_unordered(build,bad):
   print(json.dumps(row),file=f,flush=True)
   rows[row[0]]=row
   if row[1] is None:print(row,flush=True)
assert all(row[1]!=None for row in rows.values())
for tier in ['train','low','high']:
 rec=np.array([r[1:] for _,_,rr in rows.values() for r in rr if r[0]==tier])
 print(tier,len(rec),np.round(np.percentile(rec,[0,50,95,100],axis=0),3),'rejected',sum(rec[:,3]>0),flush=True)
 if tier!='train':
  items=[str(root/f'{tier}_{i}_{j}.json') for i in range(256) for j in range(5)]
  (out/f'{tier}.json').write_text(json.dumps(items))
# group by model then assign complete groups to the least filled rank
models=collections.defaultdict(list)
for i in range(len(paths)):
 path=root/f'{i}.json'
 d=json.load(open(path));models[d['object_model_id']].append(str(path))
groups=[[] for _ in range(4)]
rng=np.random.default_rng(1729)
for group in sorted(models.values(),key=len,reverse=True):min(groups,key=len).extend(group)
for g in groups:
 print('rank',len(g));rng.shuffle(g);g.extend(g[:1024-len(g)])
alloc=[g[i] for i in range(1024) for g in groups]
assert len(set(alloc))==2954 and len(alloc)==4096
(out/'train4096.json').write_text(json.dumps(alloc))
