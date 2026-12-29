import os,json,re,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,trimesh
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import ConvexHull
out=Path(os.environ['Y']); p=Path(os.environ['P'])
u=next((Path(os.environ['B'])/'dexfly-code/assets').glob('sharpa*/generated/*.urdf'))
tree=ET.parse(u)
def vec(o,k):return np.fromstring(o.get(k,'0 0 0'),sep=' ')
def geom(o):return vec(o,'xyz'),Rot.from_euler('xyz',vec(o,'rpy'))
meshes={}
for l in tree.findall('link'):
 for m in l.findall('collision'):
  s=m.find('geometry/mesh')
  if s is None:continue
  v=trimesh.load(u.parent/s.get('filename'),process=False).vertices
  t,r=geom(m.find('origin'));v=r.apply(v[ConvexHull(v).vertices])+t
  meshes[l.get('name')]=np.vstack([meshes.get(l.get('name'),np.empty((0,3))),v])
def hand(a):
 names=list(a['joint_names']);f={'right_hand_C_MC':(np.zeros(3),Rot.identity())}
 for j in tree.findall('joint'):
  parent=j.find('parent').get('link')
  if parent not in f:continue
  t,w=f[parent];v,r=geom(j.find('origin'))
  if j.get('type')!='fixed':r=r*Rot.from_rotvec(vec(j.find('axis'),'xyz')*a['joint_pos'][80,names.index(j.get('name'))])
  f[j.find('child').get('link')]=(t+w.apply(v),w*r)
 vs=np.vstack([f[n][1].apply(v)+f[n][0] for n,v in meshes.items()])
 return vs[ConvexHull(vs).vertices]
def quat(r):
 q=r.as_quat()[:,[3,0,1,2]]
 q[1:]*=np.cumprod(np.where((q[:-1]*q[1:]).sum(-1)<0,-1,1))[:,None]
 return q
def rot(q):return Rot.from_quat(q[:,[1,2,3,0]])
def peak(x):return float(np.linalg.norm(x,axis=-1).max())
def speeds(x,r):
 v=np.diff(x,axis=0)*30;w=(r[1:]*r[:-1].inv()).as_rotvec()*30
 return [peak(v),peak(np.diff(v,axis=0)*30),np.degrees(peak(w)),np.degrees(peak(np.diff(w,axis=0)*30))]
def smooth(n):
 t=np.linspace(0,1,n+1)[1:,None]
 return t**3*(10+t*(-15+6*t))
def clearance(x,r,v):return (r.as_matrix()[:,2,:]@v.T).min(1)+x[:,2]
from dexfly_training.hoi.system0_v1.transport_motion import sample, END, LIFT
def main():
 ds=json.load(open('selected.json'));records=[];paths=[]
 for i,d in enumerate(ds):
  a=dict(np.load(d['reference']));hv=hand(a)
  vs=np.vstack([np.fromstring(re.sub('[(),]',' ',l.split('[')[-1].split(']')[0]),sep=' ').reshape(-1,3) for l in Path(d['object_usd']).read_text().splitlines() if 'point3f[] points =' in l])
  vs=vs[ConvexHull(vs).vertices];np.save(out/f'v{i}.npy',vs)
  # Equivalent global orientation with sufficient margin to XYZ singularities.
  candidates=[]
  for deg in range(-180,180,5):
   y=Rot.from_euler('z',deg,degrees=True)
   e=(y*rot(a['root_quat_wxyz'][:81])).as_euler('XYZ')
   if abs(e).max()<3.13 and abs(np.diff(e,axis=0)).max()<.15:
    candidates.append((abs(e[:,1]).max(),abs(deg),deg))
  deg=min(candidates)[2];yaw=Rot.from_euler('z',deg,degrees=True)
  w=yaw*rot(a['root_quat_wxyz'][:81]);hpos=yaw.apply(a['root_pos_w'][:81])
  oo=yaw.apply(a['object_pose'][:81,:3]);oq=yaw*rot(a['object_pose'][:81,3:])
  hp=hpos[80];hq=w[80];o=oo[80];rng=np.random.default_rng(122900+i)
  height=rng.uniform(.225,.35)
  omega=(hq*w[79].inv()).as_rotvec();dv=hp-hpos[79]+np.cross(omega,o-hp)
  t=np.arange(1,LIFT+1)[:,None];u=np.minimum(t/12,1)
  l=t*(1-6*u**2+8*u**3-3*u**4);rv=l*omega
  offset=l*dv;z=height*smooth(LIFT)[:,0];offset[:,2]+=z
  base=clearance(o[None],oq[80:81],vs)[0]
  gap=clearance(o+offset,Rot.from_rotvec(rv)*oq[80],vs)
  offset[:,2]+=l[:,0]*max(0,float(((base+z[:11]-gap[:11])/l[:11,0]).max()))
  radius=max(np.linalg.norm(vs,axis=1).max(),np.linalg.norm(hq.apply(hv)+hp-o,axis=1).max())
  for j in range(5):
   k=i*5+j
   for _ in range(100):
    wp,wr,op,r,m=sample(rng,j,height,o,hp,hq,(offset,rv),high=True)
    cg=clearance(op,r*oq[80],vs);ch=clearance(wp,wr,hv)
    if min(cg[35:].min(),ch[35:].min())>=.012:break
   else:raise RuntimeError(k)
   f=dict(root_pos_w=np.vstack([hpos,wp]),root_quat_wxyz=quat(Rot.concatenate([w,wr])),
      object_pose=np.c_[np.vstack([oo,op]),quat(Rot.concatenate([oq,r*oq[80]]))],
      joint_pos=np.vstack([a['joint_pos'][:81],np.repeat(a['joint_pos'][80:81],END-80,0)]),
      joint_names=a['joint_names'],timestamps_s=np.arange(END+1)/30)
   Q=rot(f['root_quat_wxyz']);x=f['root_pos_w'];ob=f['object_pose']
   rel=Q[80:].inv().apply(ob[80:,:3]-x[80:])
   ang=Q[80:].inv()*rot(ob[80:,3:])
   assert peak(rel-rel[0])<1e-6 and (ang.inv()*ang[0]).magnitude().max()<1e-6
   sp=speeds(x[79:],Q[79:]);assert np.all(np.array(sp)<=[.7,3,150,600]),(k,sp)
   assert np.max(abs(yaw.inv().apply(x[:81])-a['root_pos_w'][:81]))<1e-6
   dst=out/f'{k:03}.npz';np.savez_compressed(dst,**f)
   desc=out/f'{k:03}.json';desc.write_text(json.dumps(dict(d,reference=str(dst),key=d['key']+'_m'+str(j),transport_radius=radius)))
   paths.append(str(desc));m.update(k=k,i=i,yaw=deg,minObj=float(cg[35:].min()),minHand=float(ch[35:].min()),speed=sp)
   records.append(m)
  print(i,deg,round(height,3),round(radius,3),flush=True)
 (out/'manifest.json').write_text(json.dumps(paths));(out/'stats.json').write_text(json.dumps(records))
 print('READY',len(records))
if __name__=='__main__':main()
