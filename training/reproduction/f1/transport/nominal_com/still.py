import numpy as np
assert cmd.time_step.max()==0 and env.cfg.decimation==8 and abs(env.physics_dt-1/240)<1e-9
assert env.cfg.events.object_com.params["offset_m"]==0
obj=env.scene["object"].root_physx_view
with torch.inference_mode():
    robot=cmd.robot
    q=robot.data.joint_pos.clone()
    q[:,cmd.wrist_ids]=0.
    assert robot.joint_names[cmd.wrist_ids[2]]=='right_pos_z'
    q[:,cmd.wrist_ids[2]]=.85
    robot.write_joint_state_to_sim(q,torch.zeros_like(q))
    robot.set_joint_position_target(q)
    env.scene.write_data_to_sim()
    poses=[obj.get_transforms().clone()]
    vel=[];hand=[]
    for i in range(640):
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
        if i%8==7:
            poses.append(obj.get_transforms().clone())
            vel.append(obj.get_velocities().clone())
            hand.append(robot.data.body_link_pose_w[:,env.v1_palm_id,2].clone())
    pose=torch.stack(poses,1).cpu().numpy()
    z=torch.stack(hand,1).cpu().numpy()
    assert z.min()>.65 and np.isfinite(pose).all()
    np.savez(a.output/'still.npz',pose=pose,palm_z=z,velocity=torch.stack(vel,1).cpu().numpy(),com=obj.get_coms().cpu().numpy(),mass=obj.get_masses().cpu().numpy())
    print("STILL",pose.shape,z.min(),flush=True)
wrapped.close()
os._exit(0)
