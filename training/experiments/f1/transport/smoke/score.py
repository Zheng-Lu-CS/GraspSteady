import os,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
out=Path(os.environ['M'])
def score(path):
 d=np.load(path)
 r=d['terms'].astype(float); alive=d['done'].cumsum(1)==0
 v=d['v'].astype(float);h=v[:,:,8];depth=v[:,:,9]
 f=d['finger'].max(-1)
 lift=((h[:,80:116]>=.03)&(f[:,80:116]>.01)&alive[:,80:116]).sum(1)>=3
 held=((h[:,-30:]>=.03)&alive[:,-30:]).all(1)&((f[:,-30:]>.01).sum(1)>=27)
 peak=np.where(alive[:,56:],depth[:,56:],0).max(1)
 clean=held&(peak<=.005)
 pos=np.clip(h/.02,0,1)*(f>.5)*v[:,:,0]*(.75+.25*np.exp(-((v[:,:,2]/.02)**2+(v[:,:,3]/np.deg2rad(20))**2)))
 load=.002*(d['measured'].astype(float)**2).sum(-1).mean(-1)
 err=[abs(pos-r[:,:,0])[alive].max(),abs(load+r[:,:,1]).max(),abs(d['r'].reshape(pos.shape)*30-r.sum(-1)).max()]
 assert max(err)<1e-4 and d['counts'].max()<64 and not r[:,:80,0].any(),err
 obj=d['obj'].astype(float);palm=d['palm'].astype(float)
 pp=Rot.from_quat(palm[:,:,[4,5,6,3]].reshape(-1,4)).inv()
 op=Rot.from_quat(obj[:,:,3:].reshape(-1,4))
 rel=pp.apply((obj[:,:,:3]-palm[:,:,:3]).reshape(-1,3)).reshape(-1,266,3)
 dist=np.linalg.norm(rel-rel[:,79:80],axis=2)
 rot=pp*op
 angle=(Rot.from_quat(rot[79::266].as_quat().repeat(266,axis=0)).inv()*rot).magnitude().reshape(-1,266)
 o=np.load(path.parent/'ref.npz')['o'][:,:,2]
 prog=np.clip((np.minimum(obj[:,:,2],o[:,1:])-o[:,:1])/(o[:,116:117]-o[:,:1]),0,1)
 rebuilt=np.clip(h/.02,0,1)*(f>.5)*prog*(.75+.25*np.exp(-((dist/.02)**2+(angle/np.deg2rad(20))**2)))
 rebuilt[:,:80]=0
 err.append(abs(rebuilt-r[:,:,0])[alive].max())
 a=d['act'][:,56:80]
 net=r.sum(-1)*alive
 result=dict(lift=lift,held=held,clean=clean,peak=peak,clip=(abs(a)>1).mean((1,2)),lock=((a.min(1)>1)|(a.max(1)<-1)).mean(1),net=net,force=d['force'].sum(-1).max(1),initial=d['initial'],load=load.mean(1),positive=r[:,:,0].mean(1),done=~alive[:,-1],dist=dist[:,-30:].mean(1),angle=angle[:,-30:].mean(1))
 np.savez(path.parent/(path.stem+'_summary.npz'),**result)
 print(path.parent.name,path.stem,len(held),lift.sum(),held.sum(),clean.sum(),(~alive[:,-1]).sum(),'err',np.round(err,7),'clip',round(result['clip'].mean(),4),flush=True)
 return result
if __name__=='__main__':
 for key in sys.argv[1:]:
  path=out/key
  score(path/('teacher.npz' if (path/'teacher.npz').exists() else key.split('/')[-1].removeprefix('cf_')+'.npz'))
