"""Opt-in F1 training checks, for fixed Dexonomy scene banks."""

import json, hashlib
import torch
import torch.distributed as dist


@torch.no_grad()
def sync_reference(bank, paths, rank, world, policy, sonic, output):
    # Each path contributes exactly once even if allocated on multiple ranks.
    first = {}
    for i, p in enumerate(paths):
        first.setdefault(p, i)
    local = [i // world for i in first.values() if i % world == rank]
    ids = bank["mapping"][local]
    x = bank["features"][ids].double()
    active = (
        bank["mask"][ids]
        & (
            torch.arange(x.size(1), device=x.device)[None, :]
            < bank["lengths"][ids, None]
        )[..., None]
    )
    assert torch.isfinite(x[active]).all()
    high = (
        float((x[..., 22:25] * 0.2).norm(dim=-1).masked_fill(~active[..., 22], 0).max())
        if len(local)
        else 0
    )
    (output / "palm_max_m.txt").write_text(str(high))
    count = active.sum((0, 1))
    total = x.masked_fill(~active, 0).sum((0, 1))
    if world > 1:
        dist.all_reduce(count)
        dist.all_reduce(total)
    assert (count > 0).all()
    mean = total / count
    m2 = (x - mean).masked_fill(~active, 0).square().sum((0, 1))
    if world > 1:
        dist.all_reduce(m2)
    std = (m2 / count).sqrt().clamp_min(0.05)
    mean[46:55], std[46:55] = 0, 1
    for k, v in [("mean", mean.float()), ("std", std.float())]:
        bank[k].copy_(v)
        getattr(policy.actor, "reference_" + k).copy_(v)
        sonic["reference_" + k] = v.tolist()
    (output / "reference.json").write_text(
        json.dumps(
            dict(
                n=len(first),
                local=len(local),
                sha=hashlib.sha256(json.dumps(sorted(first)).encode()).hexdigest(),
                counts=count.tolist(),
                mean=mean.tolist(),
                std=std.tolist(),
            )
        )
    )
    # Independent CPU reduction in trajectory order for audit.
    import numpy as np

    np.savez(
        output / "moments.npz",
        ids=[i * world + rank for i in local],
        s=x.masked_fill(~active, 0).sum(1).cpu().numpy(),
        ss=x.masked_fill(~active, 0).square().sum(1).cpu().numpy(),
        n=active.sum(1).cpu().numpy(),
    )


def audit(runner, env, output):
    alg = runner.alg
    policy = alg.policy
    orig = alg.update

    def update():
        st = alg.storage
        with torch.no_grad():
            o = st.observations.flatten(0, 1)
            a, c = policy.get_actor_obs(o), policy.get_critic_obs(o)
            assert (a.size(1), c.size(1)) == (1634, 1786)
            na, nc = policy.actor_obs_normalizer, policy.critic_obs_normalizer
            y, z = na(a), nc(c)
            m = a[:, na.mask_indices]
            assert ((m == 0) | (m == 1)).all() and torch.equal(m, y[:, na.mask_indices])
            ref = a[:, 896:]
            from .hoi.system0_v1.sonic_reference import unpack_reference

            x, mask, valid = unpack_reference(ref, 6)
            active = mask & valid[..., None]
            u = (
                (x - policy.actor.reference_mean) / policy.actor.reference_std
            ).masked_fill(~active, 0)
            report = {}
            for k, v in dict(
                raw=a,
                critic=z[:, :1048],
                state=y[:, :896],
                q=y[:, :880].reshape(-1, 110)[:, :22],
                dq=y[:, :880].reshape(-1, 110)[:, 22:44],
                force=y[:, :880].reshape(-1, 110)[:, 75:105],
                obj=y[:, 880:896],
                ref=u,
                reward=st.rewards,
                adv=st.advantages,
                returns=st.returns,
            ).items():
                assert torch.isfinite(v).all(), k
                t = v.abs().flatten()
                report[k] = [
                    v.mean().item(),
                    v.std().item(),
                    torch.quantile(t[:: max(1, t.numel() // 50000)], 0.99).item(),
                    t.max().item(),
                    (t > 10).float().mean().item(),
                ]
            report["top"] = y[:, :896].abs().amax(0).topk(5).indices.tolist()
            obj = a[:, 880:895]
            report["object_max_m_mps_radps"] = [
                float(v.norm(dim=1).max())
                for v in (obj[:, :3] * 0.2, obj[:, 9:12] * 0.5, obj[:, 12:] * 5.0)
            ]
            report["object_gt1m"] = int((obj[:, :3].norm(dim=1) > 5).sum())
            report["outliers"] = [
                float((norm.stats(v[:, : norm.width]).abs() > 10).float().mean())
                for norm, v in [(na, a), (nc, c)]
            ]
            report["valid"] = valid.float().mean().item()
            report["count"] = na.stats.count.item()
            if not hasattr(update, "saved"):
                torch.save(o[:16].to_dict(), output / "probe.pt")
                update.saved = True
            before = [
                next(l.parameters()).detach().clone()
                for l in (policy.actor.encoder, policy.actor.control, policy.critic)
            ]
        losses = orig()
        report["delta"] = [
            float((next(l.parameters()).detach() - p).norm())
            for p, l in zip(
                before, (policy.actor.encoder, policy.actor.control, policy.critic)
            )
        ]
        report["loss"] = {k: float(v) for k, v in losses.items()}
        with (output / "audit.jsonl").open("a") as f:
            print(json.dumps(report, allow_nan=False), file=f)
        return losses

    alg.update = update


def instruments(env, output):
    obj = env.scene["object"].root_physx_view
    robot = env.scene["robot"]

    def bounds(x):
        return [float(x.min()), float(x.mean()), float(x.max())]

    values = {}
    for key, get in [
        ("object_mu", lambda: obj.get_material_properties()[..., :2]),
        ("robot_mu", lambda: robot.root_physx_view.get_material_properties()[..., :2]),
        ("com", lambda: obj.get_coms()[..., :3]),
        ("kp", lambda: robot.data.joint_stiffness),
        ("kd", lambda: robot.data.joint_damping),
    ]:
        try:
            values[key] = bounds(get())
        except Exception as e:
            values[key] = str(e)
    cmd = env.command_manager.get_term("reference")
    for name, ids in [("hand", cmd.hand_ids), ("wrist", cmd.wrist_ids)]:
        for key in ["joint_stiffness", "joint_damping"]:
            orig = getattr(robot.data, "default_" + key)[:, ids]
            current = getattr(robot.data, key)[:, ids]
            values[name + "_" + key] = bounds((current / orig)[orig > 0])
    for term in env.action_manager._terms.values():
        if hasattr(term, "_delay_steps"):
            values["delays"] = torch.bincount(term._delay_steps, minlength=4).tolist()
            reset = term.reset

            def checked(ids=None, *, env_ids=None, t=term, fn=reset):
                i = ids if env_ids is None else env_ids
                fn(i)
                idx = slice(None) if i is None else i
                assert torch.equal(
                    t._delay_targets[idx],
                    t._previous_targets[idx][:, None, :].expand_as(
                        t._delay_targets[idx]
                    ),
                )

            term.reset = checked
    from .hoi.system0_v1 import sonic_environment as se

    measure = se._observed_object_state

    def check(e, pose, twist):
        fresh = ~e._sonic_pose_valid
        result = measure(e, pose, twist)
        q = e._sonic_pose_queue[fresh]
        assert torch.equal(q, q[:, :1].expand_as(q))
        return result

    se._observed_object_state = check
    (output / "physical.json").write_text(json.dumps(values))


@torch.no_grad()
def resume_check(runner, path, output):
    from tensordict import TensorDict

    p = runner.alg.policy
    dev = next(p.parameters()).device
    data = torch.load(path, map_location=dev, weights_only=False)
    assert all(
        torch.equal(v, data["model_state_dict"][k]) for k, v in p.state_dict().items()
    )
    obs = TensorDict(
        torch.load(path.parent / "probe.pt", map_location=dev, weights_only=False),
        batch_size=[16],
    )
    for opt, key in (
        (runner.alg.optimizer, "optimizer_state_dict"),
        (runner.alg.critic_optimizer, "critic_optimizer_state_dict"),
    ):
        saved = data[key]["state"]
        for i, vals in opt.state_dict()["state"].items():
            assert all(torch.equal(v.cpu(), saved[i][k].cpu()) for k, v in vals.items())
    p.eval()
    act = p.act_inference(obs).clone()
    import copy

    other = copy.deepcopy(p)
    other.load_state_dict(data["model_state_dict"])
    diff = float((act - other.act_inference(obs)).abs().max())
    assert diff == 0
    p.train()
    (output / "restored.json").write_text(
        json.dumps(dict(action_error=diff, step=runner.current_learning_iteration))
    )
