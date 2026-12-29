from dexfly_training.hoi.system0_v1.sonic_environment import sonic_actor_reference, sonic_critic_reference
from dexfly_training.hoi.system0_v1.sonic_reference import unpack_reference, build_bank
from dexfly_training.hoi.system0_v1.transport_motion import refresh
with torch.inference_mode():
    cmd.cfg.random_start=True
    cmd.cfg.random_start_max_frac=.98
    starts=[];selected=[];changed=[];err=[]
    for trial in range(3):
        before=cmd.ref_wrist.clone()
        wrapped.reset()
        starts.extend(cmd.time_step.tolist());selected.extend(cmd.transport_hidden.tolist())
        changed.append(int(((cmd.ref_wrist-before).abs().amax((1,2))>.0001).sum()))
        assert (before[:,:81]==cmd.ref_wrist[:,:81]).all()
        assert cmd.time_step.max()<=80 and not env.v1_anchor_valid.any()
        assert all(t['clearance']>=.012 for t in cmd.transport_meta.values())
        (a.output/f'params_{trial}.json').write_text(json.dumps(cmd.transport_meta))
    print('RSI',min(starts),max(starts),sum(selected),changed,flush=True)
    assert max(starts)<=80 and min(changed)>150 and 0<sum(selected)<len(selected)
    old=cmd.ref_wrist.clone()
    refresh(cmd,torch.tensor([0,2],device=env.device),env.cfg.transport)
    assert torch.equal(old[3:],cmd.ref_wrist[3:]) and not torch.equal(old[0],cmd.ref_wrist[0])
    # Probe the preview boundary, late transport, and unmasked privileged stream.
    old=cmd.time_step.clone()
    newbank=build_bank(cmd,env.v1_fk)
    for frame in [0,65,66,79,80,96,135,199,261]:
        cmd.time_step.fill_(frame)
        actor=sonic_actor_reference(env);critic=sonic_critic_reference(env)
        before=env.sonic_bank;env.sonic_bank=newbank
        check=sonic_critic_reference(env);env.sonic_bank=before
        err.append(float((check-critic).abs().max()))
        F,M,V=unpack_reference(actor,6);Fc,Mc,Vc=unpack_reference(critic,6)
        assert torch.equal(actor[~cmd.transport_hidden],critic[~cmd.transport_hidden])
        assert torch.equal(F[:,:,:22],Fc[:,:,:22]) and torch.equal(V,Vc)
        if frame>=66:
            assert not M[cmd.transport_hidden,-1,22:].any()
            assert Mc[cmd.transport_hidden,-1,22:].any()
    cmd.time_step.copy_(old)
    print('LIVE BANK ERR',err,flush=True)
    print('CHECK',max(err),flush=True)
    wrapped.reset()
    obs=wrapped.get_observations()
    for i in range(160):
        act=policy.act_inference(obs)
        obs,r,done,_=wrapped.step(act)
        assert torch.isfinite(act).all() and torch.isfinite(r).all()
        assert torch.isfinite(env.transport_values).all()
        assert (env.transport_values[:,11]<=14.0001).all()
        assert not ((cmd.time_step<80)&env.v1_anchor_valid).any()
        assert not ((cmd.time_step>80)&~env.v1_anchor_valid).any()
    report=dict(resets=len(starts),min_frame=min(starts),max_frame=max(starts),masked=sum(selected),
        changed=changed,bank_error=max(err),steps=160,counts=int(env.transport_counts.max()))
    assert max(err)<.001
    (a.output/'verified.json').write_text(json.dumps(report))
    print('ONLINE_OK',report,flush=True)
