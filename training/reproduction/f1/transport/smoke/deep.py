from score import *
import csv
rows=[]
for key in ['low','hard']:
 ds=[np.load(out/(key+str(n))/'teacher_summary.npz') for n in [0,200]]
 ret=[d['net']@(.99**np.arange(266))/30 for d in ds]
 for j,d in enumerate(ds):
    f=out/(key+str(200*j))
    seq=json.load(open(f/'params/sequences.json'))
    data=np.load(f/'series.npz')
    v=data['values'];alive=data['done'].cumsum(1)==0
    bad=(v[:,:,9]>.005)&alive;bad[:,:56]=False
    last=np.zeros(len(bad),int);peak=last.copy()
    for c in bad.T:
        last=(last+1)*c
        peak=np.maximum(peak,last)
    h=d['clean']
    inverted=(~h)&ds[1-j]['clean']&(ret[j]>ret[1-j])
    print(key,j,'max consecutive',peak.max(),'deep',sum(peak>0),'high',sum((peak>0)&(ret[j]>np.median(ret[j][h]))),'inversions',inverted.sum(),'deep inversions',np.where(inverted&(peak>0))[0])
    for i in np.where((peak>0)|inverted|d['done'])[0]:
        rows.append(dict(tier=key,update=j*200,slot=i,config=i//5,motion=i%5,key=json.load(open(seq[i]))['key'],mm=round(d['peak'][i]*1000,3),deep_frames=int(d['deep'][i]),longest=int(peak[i]),held=int(d['held'][i]),early=int(d['done'][i]),ret=round(ret[j][i],5),other=round(ret[1-j][i],5),wrong=int(inverted[i])))
with (out/'risk.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
