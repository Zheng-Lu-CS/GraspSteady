"""Independent palm pose and support checks on saved control transitions."""
from pathlib import Path
import os
import numpy as np
from scipy.spatial.transform import Rotation as Rot
p=Path(os.environ['Y'])
for rep in [1,2]:
    rd=p/f'replay{rep}'
    ref=np.load(rd/'ref.npz')
    idx=list(ref['bodies']).index('right_hand_C_MC')
    for name in ('pd','teacher'):
        data=np.load(rd/f'{name}.npz')
        link=data['links'][:,:,idx].astype(float)
        obj=data['obj'].astype(float)
        v=data['values']
        keep=data['done'].cumsum(1)==0
        keep[:,:80]=False
        errors=[]
        for k in range(len(obj)):
            q=Rot.from_quat(link[k][:,[4,5,6,3]]).inv()
            t=q.apply(obj[k,:,:3]-link[k,:,:3])
            r=q*Rot.from_quat(obj[k,:,3:])
            a=(r[80].inv()*r[1:]).magnitude()
            d=np.linalg.norm(t[1:]-t[80],axis=1)
            st=np.exp(-.5*((d/.02)**2+(a/np.deg2rad(20))**2))
            errors.append(np.max(np.abs(np.c_[d,a,st]-v[k,:,2:5])[keep[k]],axis=0))
        print(rep,name,'max error',np.max(errors,0),flush=True)
        assert np.array_equal(v[:,:,1][keep]>0,(data['forces'][:,1:].max(-1)>.5)[keep])
        assert np.all(np.max(errors,0)<[.0001,.002,.001])
        if name=='teacher':
            for title,mask in [('stable',(v[:,:,2]<.01)&(v[:,:,3]<.175)),('slip',(v[:,:,2]>.04)|(v[:,:,3]>.70))]:
                for left,right in [(80,116),(116,266)]:
                    good=keep & mask & (v[:,:,9]<=.005)&(v[:,:,8]>=.03)&(v[:,:,1]>0)
                    x=v[:,left:right][good[:,left:right]]
                    if len(x):print(title,left,len(x),'progress, bonus, raw, guarded',np.round(x[:,[0,6,7,11]].mean(0),3))
