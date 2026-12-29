from generate import *
import gzip
rd=out/'replay1';ref=dict(np.load(rd/'ref.npz'));w=ref['w'];data=[]
for mode in ['ref','pd','teacher']:
 if mode!='ref':
  d=dict(np.load(rd/(mode+'.npz')));p=d['links'][:,:,7]
 seq=[]
 for k in range(155):
  if mode=='ref':
   x=w[k,:,:3].astype(float);q=Rot.from_euler('XYZ',w[k,:,3:])
  else:x=p[k,:,:3].astype(float);q=rot(p[k,:,3:])
  v=np.diff(x,axis=0)*30;omega=(q[1:]*q[:-1].inv()).as_rotvec()*30
  def n(a):return np.linalg.norm(a,axis=-1)
  # backwards differences; acceleration plotted on middle frame
  u=np.c_[np.r_[0,n(v)],np.r_[0,n(np.diff(v,axis=0))*30,0],np.r_[0,np.degrees(n(omega))],np.r_[0,np.degrees(n(np.diff(omega,axis=0)))*30,0]]
  if mode!='ref' and d['done'][k].any():
   t=np.flatnonzero(d['done'][k])[0];u[t:,1::2]=0;u[t+1:]=0
  seq.append(u)
 data.append(np.array(seq))
a=np.stack(data,axis=1)
for i in range(3):
 x=a[:,i,80:];print(i,x.max((0,1)),[(x[:,:,3]>600).any(1).sum(),(x[:,:,1]>3.0).any(1).sum(),((x[:,:,3]>600)|(x[:,:,1]>3.0)).any(1).sum()])
 print('start',x[:,:36].max((0,1)),'later',x[:,36:].max((0,1)))
print('approach',a[:,0,:80].max((0,1)))
with gzip.open(out/'curves.gz','wb') as f:f.write(np.rint(a*[10000,1000,100,10]).astype('<i4').tobytes())
print('size',(out/'curves.gz').stat().st_size)
print('hand speed transition',np.percentile(abs(ref['q'][:,80]-ref['q'][:,79]).max(1)*30,[0,50,95,100]))
print('finger order',ref['names'][:6])
