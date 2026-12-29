from score import *
def compare(src,target,start):
 a=np.load(src);b=np.load(target)
 assert np.allclose(a['initial'],b['initial'],rtol=0,atol=1e-6)
 def r(d):return d['net'][:,start:]@(.99**np.arange(266-start))/30
 sel=a['clean']&~b['clean']
 wrong=sel&(r(b)>r(a))
 print(str(target.parent.name),sel.sum(),wrong.sum(),np.where(wrong)[0].tolist(),round((r(a)-r(b))[sel].mean(),4) if sel.any() else None)
for m,n in [('open',0),('drop116',116),('drop236',236),('squeeze',80)]:
 compare(out/'cal0/teacher_summary.npz',out/m/(m+'_summary.npz'),n)
