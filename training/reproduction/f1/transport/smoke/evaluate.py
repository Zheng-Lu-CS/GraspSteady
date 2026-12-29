import numpy as np
from dexfly_training.hoi.system0_v1.environment import _object_contact_by_finger
checkpoint=torch.load(os.environ["CHECKPOINT"],map_location=a.device,weights_only=False)
assert int(checkpoint['sonic_completed_updates'])==int(os.getenv('EXPECTED','1200'))
policy=runner.alg.policy
policy.load_state_dict(checkpoint['model_state_dict'],strict=True)
for k in ['mean','std']:
    env.sonic_bank[k].copy_(getattr(policy.actor,'reference_'+k))
policy.eval()
obj=env.scene['object'].root_physx_view
hand=env.action_manager.get_term('hand')
print('VALID',torch.unique(cmd.valid_steps),cmd.env_episode[:10],cmd.robot.body_names,flush=True)
assert (cmd.valid_steps==267).all() and (cmd.env_episode==torch.arange(env.num_envs,device=a.device)).all()
assert cmd.ref_wrist[:,:,3:].abs().max()<=torch.pi and cmd.ref_wrist[:,:,3:].diff(dim=1).abs().max()<.201
print('LIMITS',cmd.robot.data.joint_pos_limits[0,cmd.wrist_ids],flush=True)
np.savez(a.output/'ref.npz',w=cmd.ref_wrist.cpu().numpy(),q=cmd.ref_hand.cpu().numpy(),o=cmd.ref_object_pos.cpu().numpy(),oq=cmd.ref_object_quat.cpu().numpy(),names=[cmd.robot.joint_names[i] for i in cmd.hand_ids],bodies=cmd.robot.body_names)
oldapply=hand.apply_actions
def fixed():
    cmd.robot.set_joint_position_target(cmd.ref_hand[cmd.env_episode,cmd.time_step],joint_ids=cmd.hand_ids)
from dexfly_training.hoi.system0_v1.environment import CONTACT_BODIES,_object_contact_by_link,_object_contact_by_finger
import time,json
robot=cmd.robot
ids=cmd.hand_ids
view=robot.root_physx_view
import xml.etree.ElementTree as ET
urdf=ET.parse(Path(os.environ['G'])/'assets/sharpa_floating_v1/generated/right_sharpa_floating.urdf')
eff={j.get('name'):float(j.find('limit').get('effort')) for j in urdf.findall('joint') if j.find('limit') is not None}
lim=torch.tensor([eff[robot.joint_names[i]] for i in ids],device=env.device).expand(env.num_envs,-1).contiguous()
robot.write_joint_effort_limit_to_sim(lim,joint_ids=ids)
assert torch.equal(view.get_dof_max_forces()[:,ids].cpu(),lim.cpu())
print('ACTUAL',env.physics_dt,env.step_dt,env.cfg.decimation,cfg.sim.physx.max_position_iteration_count,cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count,flush=True)
assert abs(env.step_dt-1/30)<1e-7
np.savez(a.output/'params.npz',limits=view.get_dof_max_forces()[:,ids].cpu(),kp=view.get_dof_stiffnesses()[:,ids].cpu(),kd=view.get_dof_dampings()[:,ids].cpu(),links=CONTACT_BODIES,lo=env.v1_real_hand_bounds.cpu())
step0=env.sim.step
def hook(*args,**kw):
    x=step0(*args,**kw)
    subt.append(view.get_dof_projected_joint_forces()[:,ids].clone())
    return x
with torch.inference_mode():
 for rep,mode in enumerate(os.environ['MODES'].split()):
    if rep==0:env.sim.step=hook
    hand.apply_actions=fixed if mode=='pd' else oldapply
    if rep:wrapped.reset()
    assert (cmd.time_step==0).all()
    obs=wrapped.get_observations()
    logs=[];subt=[];times=[]
    subt.clear()
    initial=obj.get_transforms().clone()
    for i in range(266):
        act=policy.act_inference(obs).clone() if mode!='pd' else torch.zeros((env.num_envs,22),device=a.device)
        flex=[j for j in range(22) if robot.joint_names[ids[j]].endswith(('PIP','DIP','IP','MCP_FE'))]
        if mode=='open':act[:]=-1
        if mode.startswith('drop') and i>=int(mode[4:]):act[:]=-1
        if mode=='squeeze' and i>=80:act[:,flex]=1.
        if mode=='freeze' and i==80:frozen=act.clone()
        if mode=='freeze' and i>=80:act.copy_(frozen)
        obs,reward,done,_=wrapped.step(act)
        logs.append([done.clone(),env.transport_depths.clone(),_object_contact_by_link(env),env.transport_values.clone(),_object_contact_by_finger(env),env.transport_counts.amax(1),act.clone(),env.reward_manager._step_reward.clone(),reward.clone(),obj.get_transforms().clone(),robot.data.body_link_pose_w[:,env.v1_palm_id].clone()])
        if i%100==0:print(mode,i,flush=True)
    print('TERMS',env.reward_manager.active_terms,runner.alg.gamma,flush=True)
    data={k:torch.stack(v,1).cpu().numpy() for k,v in zip(['done','depth','force','v','finger','counts','act','terms','r','obj','palm'],zip(*logs))}
    data['measured']=torch.stack(subt,1).view(env.num_envs,266,env.cfg.decimation,22).cpu().numpy()
    data['initial']=initial.cpu().numpy()
    assert all(np.isfinite(v).all() for v in data.values())
    assert torch.equal(view.get_dof_max_forces()[:,ids].cpu(),lim.cpu())
    np.savez(a.output/(mode+'.npz'),**data)
    print('DONE',mode,data['counts'].max(),np.max(data['depth']),flush=True)
env.sim.step=step0
wrapped.close()
os._exit(0)
