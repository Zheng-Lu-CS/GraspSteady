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
records=[];qhist=[];posehist=[]
palms=[];targets=[]
def palm_state():
    base=cmd.robot.data.body_state_w[:,env.v1_palm_id]
    return torch.cat([base[:,:3]-env.scene.env_origins,base[:,[4,5,6,3]],cmd.robot.data.joint_pos[:,cmd.hand_ids]],1)
with torch.inference_mode():
    if hasattr(hand,"_delay_steps"):
        np.savez(a.output/"dr.npz",delay=hand._delay_steps.cpu().numpy(),wrist=cmd.wrist_offset.cpu().numpy(),mass=obj.get_masses().cpu().numpy(),bias=env._sonic_pose_bias_pos.cpu().numpy(),initial=initial.cpu().numpy())
    np.savez(a.output/"physical.npz",com=obj.get_coms().cpu().numpy(),kp=cmd.robot.root_physx_view.get_dof_stiffnesses().cpu().numpy(),kd=cmd.robot.root_physx_view.get_dof_dampings().cpu().numpy())
    palms.append(palm_state())
    obs=wrapped.get_observations()
    for i in range(266):
        act=policy.act_inference(obs)
        if i==int(os.environ["START"]):anchor=act.clone()
        if i>int(os.environ["START"]):act=anchor+float(os.environ["BLEND"])*(act-anchor)
        obs,reward,done,_=wrapped.step(act)
        palms.append(palm_state())
        targets.append(hand._processed_actions.clone())
        posehist.append(obj.get_transforms().clone())
        qhist.append(cmd.robot.data.joint_pos[:,cmd.hand_ids].clone())
        records.append([v.clone() for v in (env.transport_values,_object_contact_by_finger(env),act,env.reward_manager._step_reward,done,env.transport_counts.amax(1))])
        if i%100==0:print('rollout',i,flush=True)
    np.savez(a.output/"hand.npz",palmq=torch.stack(palms,1).cpu().numpy(),origins=env.scene.env_origins.cpu().numpy())
    np.savez(a.output/"objects.npz",pose=torch.stack(posehist,1).cpu().numpy())
    v,f,a_mu,r,done,cnt=[torch.stack(u,1).cpu().numpy() for u in zip(*records)]
    assert all(np.isfinite(x).all() for x in [v,f,a_mu,r]) and cnt.max()<192
    alive=done.cumsum(1)==0
    h=v[:,:,8];finger=f.max(-1)
    held=((h[:,-30:]>=.03)&alive[:,-30:]).all(1)&((finger[:,-30:]>.01).sum(1)>=27)
    depth=np.where(alive[:,56:],v[:,56:,9],0)
    peak=depth.max(1)
    clean=held&(peak<=.005)
    lift=((h[:,80:116]>=.03)&(finger[:,80:116]>.01)&alive[:,80:116]).sum(1)>=3
    np.savez(a.output/"control.npz",mu=a_mu,target=torch.stack(targets,1).cpu().numpy(),q=torch.stack(qhist,1).cpu().numpy())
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
