import numpy as np
checkpoint=torch.load(os.environ["CHECKPOINT"],map_location=a.device,weights_only=False)
policy=runner.alg.policy
policy.load_state_dict(checkpoint["model_state_dict"],strict=True)
for k in ["mean","std"]:
    env.sonic_bank[k].copy_(getattr(policy.actor,"reference_"+k))
policy.eval()
from dexfly_training.hoi.system0_v1.transport import begin_load
begin_load(env)
env._load_ticks=None
obj=env.scene["object"].root_physx_view
contact=env.sim.physics_sim_view.create_rigid_contact_view("/World/envs/env_*/Object",filter_patterns=[],max_contact_data_count=env.num_envs*128)
step=env.sim.step
records=[]
def record(*args,**kwargs):
    result=step(*args,**kwargs)
    force=contact.get_net_contact_forces(dt=env.physics_dt).reshape(env.num_envs,3).norm(dim=1)
    records.append(torch.stack([obj.get_transforms()[:,2],force,obj.get_velocities()[:,3:].norm(dim=1)],1))
    return result
env.sim.step=record
with torch.inference_mode():
    obs=wrapped.get_observations()
    assert (cmd.time_step==0).all() and (cmd.valid_steps[cmd.env_episode]==141).all()
    initial=obj.get_transforms().clone()
    ended=[]
    from dexfly_training.hoi.system0_v1.environment import _object_contact_by_finger
    hand=env.action_manager.get_term('hand')
    targets=[]
    forces=[]
    mu=[]
    q=[]
    for i in range(140):
        action=policy.act_inference(obs)
        assert torch.isfinite(action).all()
        obs,_,done,_=wrapped.step(action)
        ended.append(done.clone())
        mu.append(action.clone())
        targets.append(hand.processed_actions.clone())
        forces.append(_object_contact_by_finger(env).clone())
        q.append(cmd.robot.data.joint_pos[:,cmd.hand_ids].clone())
    z=torch.stack(records).reshape(140,8,env.num_envs,3)
    assert torch.isfinite(z).all()
    dz=z[:,-1,:,0]-initial[:,2]
    support=z[:,:,:,1].amax(1)>.01
    live=torch.stack(ended).cumsum(0)==0
    lift=(((dz[80:]>=.03)&support[80:]&live[80:]).sum(0)>=3)
    held=(dz[-30:].amin(0)>=.03)&(support[-30:].sum(0)>=27)&live[-1]
    np.savez(a.output/'results.npz',initial=initial.cpu().numpy(),height=dz.cpu().numpy(),contact=support.cpu().numpy(),live=live.cpu().numpy(),lift=lift.cpu().numpy(),held=held.cpu().numpy(),omega=z[:,:,:,2].cpu().numpy())
    summary=dict(update=int(checkpoint['sonic_completed_updates']),n=env.num_envs,lift=int(lift.sum()),held=int(held.sum()),early_done=int((~live[-1]).sum()),omega_max=float(z[:,:,:,2].max()))
    m=torch.stack(mu)[56:80]
    joints=torch.stack(q)[79]
    summary.update(close_clip=float((m.abs()>1).float().mean()),thumb_mu=float(m[:,:,0].mean()),thumb_q=float(joints[:,0].mean()),index_q=float(joints[:,5].mean()))
    targets=torch.stack(targets)
    forces=torch.stack(forces)
    assert torch.isfinite(targets).all() and torch.isfinite(forces).all()
    low=env.v1_real_hand_bounds[:,0]+.001
    lock=((m.amin(0)>1)|(m.amax(0)<-1))
    multi=(forces[-30:]>.5).sum(-1)>=2
    summary.update(thumb_low=float((targets[56:80,:,0]<=low[0]).float().mean()),
                   index_low=float((targets[56:80,:,5]<=low[5]).float().mean()),
                   sustained_clip=float(lock.float().mean()),
                   two_finger_held=int((held & (multi.sum(0)>=27)).sum()))
    np.savez(a.output/'saturation.npz',mu=m.cpu().numpy(),end_q=joints.cpu().numpy(),
             target=targets[56:80].cpu().numpy(),finger_load=forces.cpu().numpy())
    print('GRASP'  ,summary,flush=True)
    (a.output/'grasp.json').write_text(json.dumps(summary)+'\n')
wrapped.close()
os._exit(0)
