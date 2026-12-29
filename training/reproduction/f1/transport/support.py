"""Prepare reusable hulls for fixed and online trajectory clearance checks."""
from generate import *
ds=json.load(open('selected.json'))
meta=json.load(open(out/'stats.json'))
for i,d in enumerate(ds):
    f=dict(np.load(out/f'{5*i:03}.npz'))
    hv=hand(f)
    o=f['object_pose'][80,:3]
    hp=rot(f['root_quat_wxyz'])[80].apply(hv)+f['root_pos_w'][80]-o
    vs=np.load(out/f'v{i}.npy')
    v=np.vstack([hp,rot(f['object_pose'][:,3:])[80].apply(vs)])
    shape=out/f'combined{i}.npy'
    np.save(shape,v[ConvexHull(v).vertices])
    for k in range(5*i,5*i+5):
        for name,target in [('support',shape.name),('hull',f'v{i}.npy')]:
            p=out/f'{k:03}.{name}.npy'
            if not p.exists():p.symlink_to(target)
