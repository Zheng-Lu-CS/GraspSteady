"""Stage 2. Pure scoring helpers shared with offline tests and the Isaac adapter."""
from pathlib import Path
import math
import torch
from .geometry import rotation_error, rotate, conjugate
from .transport_motion import CLOSE, LIFT, END


def components(progress, contact, pose, anchor, valid, clearance, depth):
    """Values before Isaac Lab multiplies by dt. Keep the proposed score for audit."""
    p = progress.clamp(0, 1)*valid
    distance = (pose[:, :3]-anchor[:, :3]).norm(dim=-1)
    angle = rotation_error(pose[:, 3:], anchor[:, 3:])
    stable = torch.exp(-.5*((distance/.02).square()+(angle/math.radians(20)).square()))
    base = 6*p
    bonus = 8*p*contact*stable
    raw = base+bonus
    # Require hand support and bottom clearance. Decay credit for deep overlap.
    excess = (depth-.002).clamp_min(0)
    supported = raw*contact*(clearance/.02).clamp(0, 1)
    safe = supported*torch.exp(-excess/.005)
    return torch.stack((p, contact.float(), distance, angle, stable, base, bonus,
                        raw, clearance, depth, supported, safe), dim=1)


def mask_future(packed, frames, spacing, step, selected):
    from .sonic_reference import unpack_reference, pack_reference
    f, mask, valid = unpack_reference(packed, frames)
    ix = torch.arange(frames, device=step.device)
    requested = step[:, None] + (ix*spacing).round().long()
    hidden = selected[:, None] & (requested > CLOSE) & (ix > 0)
    # Keep the fixed joint prompt. Relative twist includes centered future differences.
    channels = torch.arange(f.shape[-1], device=step.device)
    hide = hidden[..., None] & (channels >= 22)
    hide |= (selected[:, None] & (requested >= CLOSE-1))[..., None] & (channels >= 55)
    return pack_reference(f.masked_fill(hide, 0), mask & ~hide, valid)


def max_depth(sensor, n, dt):
    _, _, _, sep, count, start = sensor.contact_physx_view.get_contact_data(dt=dt)
    # Each sensor monitors one link against one object per environment.
    count, start = count.reshape(n).long(), start.reshape(n).long()
    index = torch.arange(192, device=count.device)
    live = index < count[:, None]
    addr = torch.where(live, start[:, None]+index, 0)
    depth = (-sep.flatten()[addr]).masked_fill(~live, 0).clamp_min(0).amax(-1)
    return depth, count


def score(env):
    import numpy as np
    from .environment import _object_state, _reward_goal, _object_contact_by_finger, CONTACT_BODIES
    cmd = env.command_manager.get_term("reference")
    if getattr(env.cfg, "independent_finger_filter", False):
        from .finger_control import measure
        measure(env, cmd)
    g = _reward_goal(env)
    ep, frame = cmd.env_episode, g["reference_index"]
    if not hasattr(env, '_transport_hulls'):
        hulls = {}
        seqs = [str(Path(p).with_suffix('.hull.npy')) for p in cmd.cfg.sequences]
        for path in set(seqs):
            hulls[path] = torch.as_tensor(np.load(path), device=env.device, dtype=torch.float32)
        env._transport_hulls = torch.nn.utils.rnn.pad_sequence([hulls[p] for p in seqs], batch_first=True)
    obj = env.scene["object"].data
    normal = torch.zeros_like(obj.root_pos_w)
    normal[:, 2] = 1
    axis = rotate(conjugate(obj.root_quat_w[:, [1,2,3,0]]), normal)
    height = obj.root_pos_w[:, 2]-env.scene.env_origins[:, 2]
    bottom = height+torch.bmm(env._transport_hulls, axis.unsqueeze(-1)).squeeze(-1).amin(-1)
    initial = cmd.ref_object_pos[ep, 0, 2]
    planned = cmd.ref_object_pos[ep, frame, 2]-initial
    total = cmd.ref_object_pos[ep, CLOSE+LIFT, 2]-initial
    # Transport is horizontal about the object origin after lifting.
    progress = torch.minimum(height-initial, planned)/total.clamp_min(.01)
    contact = _object_contact_by_finger(env).amax(-1) > .5
    pose, _ = _object_state(env)
    values = [max_depth(env.scene['grasp_'+name], env.num_envs, env.physics_dt) for name in CONTACT_BODIES]
    env.transport_depths = torch.stack([v[0] for v in values], 1)
    env.transport_counts = torch.stack([v[1] for v in values], 1)
    depth = env.transport_depths.amax(-1)
    valid = env.v1_anchor_valid & g["object_valid"].bool() & (frame > CLOSE)
    env.transport_values = components(progress, contact, pose, env.v1_anchor, valid, bottom, depth)
    if env.cfg.transport.get("minimal", False):
        return retention(env.transport_values)
    return env.transport_values[:, 11 if env.cfg.transport.get('guarded', False) else 7]


def depth_penalty(env):
    # Evaluated after score, including the pre-lift part.
    return ((env.transport_depths.amax(-1)-.002)/.01).clamp(0., 1.)


def retention(v):
    progress, contact, distance, angle = v[..., :4].unbind(-1)
    error = (distance/.02).square() + (angle/math.radians(20)).square()
    gate = progress * contact * (v[..., 8]/.02).clamp(0, 1)
    return gate * (.75 + .25 * torch.exp(-error))


def begin_load(env):
    """Collect projected reactions only during the eight substeps of this action."""
    if not hasattr(env, "_transport_load"):
        import xml.etree.ElementTree as ET
        cmd = env.command_manager.get_term("reference")
        robot, ids = cmd.robot, cmd.hand_ids
        view = robot.root_physx_view
        urdf = Path(__file__).resolve().parents[4] / "assets/sharpa_floating_v1/generated/right_sharpa_floating.urdf"
        limits = {j.get("name"): float(j.find("limit").get("effort"))
                  for j in ET.parse(urdf).findall("joint") if j.find("limit") is not None}
        if len(ids) != 22 or env.cfg.decimation != 8:
            raise ValueError("Expected 22 hand joints and 8 substeps")
        cap = torch.tensor([limits[robot.joint_names[i]] for i in ids], device=env.device)
        cap = cap.expand(env.num_envs, -1).contiguous()
        robot.write_joint_effort_limit_to_sim(cap, joint_ids=ids)
        if not torch.equal(view.get_dof_max_forces()[:, ids].cpu(), cap.cpu()):
            raise RuntimeError("W01 effort cap mismatch")
        env._transport_load = torch.zeros(env.num_envs, device=env.device)
        step = env.sim.step

        def measured_step(*args, **kwargs):
            result = step(*args, **kwargs)
            if env._load_ticks is not None:
                tau = view.get_dof_projected_joint_forces()[:, ids]
                env._transport_load.add_(tau.square().sum(-1))
                env._load_ticks += 1
            return result

        env.sim.step = measured_step
    env._transport_load.zero_()
    env._load_ticks = 0


def end_load(env):
    if env._load_ticks != 8:
        raise RuntimeError(f"Expected eight physics samples, got {env._load_ticks}")
    env._load_ticks = None
    return env._transport_load / 8
