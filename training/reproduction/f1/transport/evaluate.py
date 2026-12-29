import numpy as np
from dexfly_training.hoi.system0_v1.environment import _object_contact_by_finger
checkpoint=torch.load(os.environ["CHECKPOINT"],map_location=a.device,weights_only=False)
assert int(checkpoint['sonic_completed_updates'])==1200
policy=runner.alg.policy
policy.load_state_dict(checkpoint['model_state_dict'],strict=True)
for k in ['mean','std']:
    env.sonic_bank[k].copy_(getattr(policy.actor,'reference_'+k))
policy.eval()
obj=env.scene['object'].root_physx_view
hand=env.action_manager.get_term('hand')
print('VALID',torch.unique(cmd.valid_steps),cmd.env_episode[:10],cmd.robot.body_names,flush=True)
assert (cmd.valid_steps==267).all() and (cmd.env_episode==torch.arange(155,device=a.device)).all()
assert cmd.ref_wrist[:,:,3:].abs().max()<=torch.pi and cmd.ref_wrist[:,:,3:].diff(dim=1).abs().max()<.201
print('LIMITS',cmd.robot.data.joint_pos_limits[0,cmd.wrist_ids],flush=True)
np.savez(a.output/'ref.npz',w=cmd.ref_wrist.cpu().numpy(),q=cmd.ref_hand.cpu().numpy(),o=cmd.ref_object_pos.cpu().numpy(),oq=cmd.ref_object_quat.cpu().numpy(),names=[cmd.robot.joint_names[i] for i in cmd.hand_ids],bodies=cmd.robot.body_names)
oldapply=hand.apply_actions
def fixed():
    cmd.robot.set_joint_position_target(cmd.ref_hand[cmd.env_episode,cmd.time_step],joint_ids=cmd.hand_ids)
def snapshot():
    pose=obj.get_transforms().clone()
    pose[:,:3]-=env.scene.env_origins
    hp=cmd.robot.data.body_link_pose_w.clone()
    hp[:,:,:3]-=env.scene.env_origins[:,None]
    return [pose,hp,cmd.robot.data.joint_pos[:,cmd.hand_ids].clone(),_object_contact_by_finger(env).clone(),obj.get_velocities().clone()]
with torch.inference_mode():
 for rep,mode in enumerate([] if os.getenv('CHECK_ONLINE') else ['teacher','pd']):
    if rep:wrapped.reset()
    obs=wrapped.get_observations()
    assert (cmd.time_step==0).all()
    if mode=='pd':hand.apply_actions=fixed
    frames=[snapshot()];dones=[];audit=[]
    for i in range(266):
        act=policy.act_inference(obs) if mode=='teacher' else torch.zeros((155,22),device=a.device)
        assert torch.isfinite(act).all()
        obs,_,done,_=wrapped.step(act)
        audit.append([t.clone() for t in [env.transport_values,env.transport_depths,env.transport_counts,
                      env.reward_manager._step_reward,act]])
        frames.append(snapshot());dones.append(done.clone())
        if i%50==0:print('STEP',mode,i,int(done.sum()),flush=True)
    data={k:torch.stack(v,1).cpu().numpy() for k,v in zip(['obj','links','q','forces','vel'],zip(*frames))}
    data.update({k:torch.stack(v,1).cpu().numpy() for k,v in zip(['values','depth','counts','terms','action'],zip(*audit))})
    print("AUDIT",env.reward_manager.active_terms,data['values'].max((0,1)),data['counts'].max(),flush=True)
    data['done']=torch.stack(dones,1).cpu().numpy()
    assert all(np.isfinite(v).all() for v in data.values())
    print('REPLAY',mode,'done',data['done'].sum(),'lift',((data['obj'][:,-1,2]-data['obj'][:,0,2])>.03).sum(),flush=True)
    np.savez(a.output/(mode+'.npz'),**data)
if os.getenv('CHECK_ONLINE'):
    exec(compile(Path('probe.py').read_text(),'probe.py','exec'))
wrapped.close()
os._exit(0)
