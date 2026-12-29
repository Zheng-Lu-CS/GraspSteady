import torch, numpy as np


def attach(env, out, runner):
    cmd = env.command_manager.get_term("reference")
    obj = env.scene["object"].root_physx_view
    rob = cmd.robot
    view = env.sim.physics_sim_view.create_rigid_contact_view(
        "/World/envs/env_*/Object",
        filter_patterns=[],
        max_contact_data_count=env.num_envs * 128,
    )
    bank = env.sonic_bank

    def save(k, **data):
        np.savez(out / k, **{n: v.detach().cpu().numpy() for n, v in data.items()})

    save(
        "refs",
        w=cmd.ref_wrist,
        h=cmd.ref_hand,
        q=cmd.ref_object_quat,
        p=cmd.ref_object_pos,
        features=bank["features"][bank["mapping"]],
        bounds=rob.data.soft_joint_pos_limits[0, cmd.wrist_ids],
    )
    frames = []
    step = env.sim.step

    def collect(*args, **kwargs):
        result = step(*args, **kwargs)
        v = obj.get_velocities().clone()
        palm = rob.root_physx_view.get_link_velocities()[:, env.v1_palm_id].clone()
        force = (
            view.get_net_contact_forces(dt=env.physics_dt)
            .reshape(env.num_envs, 3)
            .norm(dim=-1)
        )
        j = rob.data.joint_pos_target[:, cmd.wrist_ids]
        h = rob.root_physx_view.get_dof_velocities()
        frames.append(
            torch.cat(
                (
                    env.episode_length_buf[:, None],
                    cmd.time_step[:, None],
                    v,
                    palm,
                    force[:, None],
                    j,
                    h[:, cmd.hand_ids].abs().amax(-1, keepdim=True),
                    obj.get_transforms()[:, :3] - env.scene.env_origins,
                    cmd.spatial_yaw.reshape(-1, 1),
                ),
                1,
            )
        )
        return result

    env.sim.step = collect
    update = runner.alg.update

    def log():
        save(
            "trace%02d" % log.i,
            frames=torch.stack(frames),
            obs=runner.alg.storage.observations["policy"][:, :, 892:895] * 5,
        )
        frames.clear()
        log.i += 1
        return update()

    log.i = 0
    runner.alg.update = log
