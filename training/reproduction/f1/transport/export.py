from generate import *
import csv,sys,gzip
rd=out/('replay'+sys.argv[1]);ds=json.load(open('selected.json'));ms=json.load(open(out/'stats.json'))
ref=dict(np.load(rd/'ref.npz')); bodies=list(ref['bodies']);palm=bodies.index('right_hand_C_MC')
modes=['pd','teacher'];D={m:dict(np.load(rd/(m+'.npz'))) for m in modes}
for m,d in D.items():
 print(m,'done',np.where(d['done'])[0][:10],np.where(d['done'])[1][:10],flush=True)
 for k in np.where(d['done'].any(1))[0]:
  end=np.flatnonzero(d['done'][k])[0]
  for field in ['obj','links','q','forces','vel']:d[field][k,end+1:]=d[field][k,end]
 assert set(meshes)<=set(bodies)
assert np.max(abs(D['pd']['obj'][:,0]-D['teacher']['obj'][:,0]))<1e-5
def ang(q,r):return np.rad2deg((q.inv()*r).magnitude())
def pack(x):
 assert np.isfinite(x).all()
 y=np.rint(x*np.r_[np.full(7,100000),np.full(22,5000),np.full(7,100000),[10,10,10,10,10,10,10,10]]).astype('<i4')
 return np.diff(y,axis=0,prepend=np.zeros_like(y[:1]))
rows=[];frames=[]
for k,m in enumerate(ms):
 i=m['i'];vs=np.load(out/f'v{i}.npy');w=ref['w'][k];h=w[:,:3]+[0,0,.2];hq=Rot.from_euler('XYZ',w[:,3:]);o=ref['o'][k];oq=rot(ref['oq'][k])
 c=clearance(o,oq,vs)*1000;fv=np.zeros(267)
 r=np.c_[h,hq.as_quat(),ref['q'][k],o,oq.as_quat(),c,np.zeros((267,7))]
 frames.append(pack(r))
 for name,d in D.items():
  end=int(np.flatnonzero(d['done'][k])[0]) if d['done'][k].any() else 266
  links=d['links'][k];p=links[:,palm,:3];pq=rot(links[:,palm,3:]);x=d['obj'][k,:,:3];xq=Rot.from_quat(d['obj'][k,:,3:])
  handmin=np.min([clearance(links[:,bodies.index(n),:3],rot(links[:,bodies.index(n),3:]),v) for n,v in meshes.items()],axis=0)*1e3
  we=np.linalg.norm(h-p,axis=1)*1000;wa=ang(pq,hq);pe=np.linalg.norm(x-o,axis=1)*1000;pa=ang(xq,oq)
  bottom=clearance(x,xq,vs)*1000;force=d['forces'][k];cnt=(force>.5).sum(-1);contact=force.max(-1)>.01
  lift=((bottom[81:117]>=30)&contact[81:117]).sum()>=3
  held=end==266 and bottom[-30:].min()>=30 and contact[-30:].sum()>=27
  follow=(pe<=30)&(pa<=20)
  track=held and (bottom[117:]>=30).all() and follow[117:237].mean()>=.9 and follow[-30:].mean()>=.9
  sl=slice(81,end+1)
  sp=speeds(p[79:end+1].astype(float),pq[79:end+1])
  row=dict(last=end,k=k,i=i,mode=name,motion=m['j'],key=ds[i]['key'],height_mm=1000*m['H'],distance_mm=1000*np.linalg.norm(m['v']),angle_deg=np.degrees(np.linalg.norm(m['rot'])),lift=int(lift),held=int(held),track=int(track),hold_bottom_mm=bottom[-30:].min() if end==266 else None,hand_min_mm=handmin[sl].min(),hand_full_min_mm=handmin.min(),wrist_mm_p95=np.percentile(we[sl],95),wrist_mm_max=max(we[sl]),wrist_deg_p95=np.percentile(wa[sl],95),wrist_deg_max=max(wa[sl]),end_mm=pe[end],end_deg=pa[end],follow_pct=100*follow[117:end+1].mean(),hold_contact=int(contact[-30:].sum()) if end==266 else None,start_floor_mm=c[80],min_trans_mm=c[117:].min(),max_force_N=force.max(),init_mm=pe[0])
  for n,v,t in zip(['v','a','omega','alpha'],speeds(h[79:],hq[79:]),sp):row['ref_'+n]=v;row['actual_'+n]=t
  rows.append({n:round(float(v),5) if isinstance(v,(float,np.floating)) else v for n,v in row.items()})
  frames.append(pack(np.c_[p,pq.as_quat(),d['q'][k],x,xq.as_quat(),bottom,we,wa,pe,pa,cnt,handmin,force.max(-1)]))
with open(out/'metrics.csv','w') as f:
 writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
x=np.stack(frames);print(x.shape,x.min(),x.max())
with gzip.open(out/'frames.gz','wb',compresslevel=7) as f:f.write(x.astype('<i4').tobytes())
for mode in modes:
 a=[t for t in rows if t['mode']==mode]
 for j in range(5):
  b=a[j::5];print(mode,j,*[sum(t[n] for t in b) for n in ['lift','held','track']])
 for key in ['hand_min_mm','hand_full_min_mm','wrist_mm_p95','wrist_deg_p95','wrist_mm_max','wrist_deg_max','actual_v','actual_a','actual_omega','actual_alpha','init_mm']:
  v=[t[key] for t in a];print(key,np.round(np.percentile(v,[0,50,95,100]),3),np.argmin(v),np.argmax(v))
