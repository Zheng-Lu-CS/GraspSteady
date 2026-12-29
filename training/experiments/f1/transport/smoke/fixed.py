import numpy as np
from dexfly_training.hoi.system0_v1.environment import _object_contact_by_finger
checkpoint=torch.load(os.environ["CHECKPOINT"],map_location=a.device,weights_only=False)
policy=runner.alg.policy
policy.load_state_dict(checkpoint['model_state_dict'],strict=True)
for k in ['mean','std']:
    env.sonic_bank[k].copy_(getattr(policy.actor,'reference_'+k))
policy.eval()
obj=env.scene['object'].root_physx_view
hand=env.action_manager.get_term('hand')
print('VALID',torch.unique(cmd.valid_steps),cmd.env_episode[:10],cmd.robot.body_names,flush=True)
assert (cmd.valid_steps==267).all() and (cmd.env_episode==torch.arange(env.num_envs,device=a.device)).all()
import json
assert torch.equal(cmd.time_step,torch.zeros_like(cmd.time_step))
assert torch.all(cmd.transport_hidden==(env.cfg.transport['dropout']==1.))
assert env.max_episode_length>266
initial=obj.get_transforms().clone()
records=[];qhist=[]
with torch.inference_mode():
    obs=wrapped.get_observations()
    for i in range(266):
        act=policy.act_inference(obs)
        obs,reward,done,_=wrapped.step(act)
        qhist.append(cmd.robot.data.joint_pos[:,cmd.hand_ids].clone())
        records.append([v.clone() for v in (env.transport_values,_object_contact_by_finger(env),act,env.reward_manager._step_reward,done,env.transport_counts.amax(1))])
        if i%100==0:print('rollout',i,flush=True)
    v,f,a_mu,r,done,cnt=[torch.stack(u,1).cpu().numpy() for u in zip(*records)]
    assert all(np.isfinite(x).all() for x in [v,f,a_mu,r]) and cnt.max()<64
    alive=done.cumsum(1)==0
    h=v[:,:,8];finger=f.max(-1)
    held=((h[:,-30:]>=.03)&alive[:,-30:]).all(1)&((finger[:,-30:]>.01).sum(1)>=27)
    depth=np.where(alive[:,56:],v[:,56:,9],0)
    peak=depth.max(1)
    clean=held&(peak<=.005)
    lift=((h[:,80:116]>=.03)&(finger[:,80:116]>.01)&alive[:,80:116]).sum(1)>=3
    a_mu=a_mu[:,56:80]
    row=dict(held=held,clean=clean,lift=lift,peak=peak,deep=(depth>.005).sum(1),done=~alive[:,-1],
        net=r.sum(-1)*alive,clip=(abs(a_mu)>1).mean((1,2)),lock=((a_mu.min(1)>1)|(a_mu.max(1)<-1)).mean(1),
        positive=r[:,:,0].mean(1),load=-r[:,:,1].mean(1),initial=initial.cpu().numpy(),
        force=f.sum(-1).max(1),dist=v[:,-30:,2].mean(1),angle=v[:,-30:,3].mean(1))
    q=torch.stack(qhist,1).cpu().numpy()
    row['qdiff']=np.abs(np.diff(q[:,80:],n=2,axis=1)).mean((1,2))
    np.savez(a.output/'teacher_summary.npz',**row)
    np.savez(a.output/'series.npz',values=v,force=f,terms=r,done=done,mu=a_mu)
    result=dict(update=int(checkpoint['sonic_completed_updates']),n=len(held),mask=env.cfg.transport['dropout'],lift=int(lift.sum()),held=int(held.sum()),clean=int(clean.sum()),early=int((~alive[:,-1]).sum()),clip=row['clip'].mean(),lock=row['lock'].mean(),deep=int((peak>.005).sum()))
    print('FIXED',result,flush=True)
    (a.output/'grasp.json').write_text(json.dumps(result))
wrapped.close()
os._exit(0)
