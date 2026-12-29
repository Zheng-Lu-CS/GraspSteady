from verify_baseline import *
a=None
for k in ['plainB','plainOld','plain150','plainNew']:
 if not (p/k/'teacher_summary.npz').exists():continue
 b=np.load(p/k/'teacher_summary.npz')
 if a is None:a=b
 assert np.allclose(a['initial'],b['initial'],atol=1e-6,rtol=0)
 print(k,b['lift'].sum(),b['clean'].sum(),b['deep'].sum(),round((b['lift']&b['clean']).sum()/b['lift'].sum()*100,2))
