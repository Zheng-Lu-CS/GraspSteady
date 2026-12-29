from score import *
import csv
p=out
d=list(csv.DictReader(open(p/'learning.csv')))
assert [int(float(x['update'])) for x in d]==list(range(1,201))
x=np.array([float(r['seconds']) for r in d if int(float(r['update'])) not in [1,11,21,51,101,151]])
print('steady',len(x),np.percentile(x,[5,50,95]),x.mean(),131072/x.mean(),1000*x.mean()/3600)
for k in ['positive','cost','gae1','entropy','actor_learning_rate','value_function','surrogate','ga','gc','explained','approx_kl','actor_clip','critic_clip','sync','clip_fraction','sonic/old_log_prob_max_error']:
 a=[float(x[k]) for x in d if x.get(k)]
 if a:print(k,np.round([min(a),max(a),np.mean(a[:10]),np.mean(a[-50:])],7))
