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
import json
assert env.reward_manager.active_terms==['transport_task','transport_load','transport_jitter']
with torch.inference_mode():
    obs=wrapped.get_observations()
    terms=[];deltas=[];reward_err=[];counts=[];ts=[]; qs=[]; reset=[]
    for i in range(320):
        act=policy.act(obs).clone()
        pending=hand._reset_pending.clone()
        q=cmd.robot.data.joint_pos[:,cmd.hand_ids].clone()
        delay=hand._delay_steps.clone()
        obs,reward,done,_=wrapped.step(act)
        done=done.reshape(-1).bool()
        rr=env.reward_manager._step_reward.clone()
        expected=env.jitter_raw
        reward_err.append((rr[:,2]+.001*expected).abs().max())
        deltas.append(torch.where((pending & (delay>0) & ~done)[:,None],(hand._processed_actions-q).abs(),0).max())
        counts.append(torch.stack([pending.sum(),(pending&(delay>0)).sum(),done.sum()]))
        qs.append(cmd.robot.data.joint_pos[:,cmd.hand_ids].clone())
        reset.append(pending|done)
        ts.append(expected.clone())
        terms.append(rr)
        if i%80==0:print('CAL',i,flush=True)
    q=torch.stack(qs)
    torch.save(dict(q=q.cpu(),reset=torch.stack(reset).cpu(),cost=torch.stack(ts).cpu(),terms=torch.stack(terms).cpu(),delta=torch.stack(deltas).cpu(),counts=torch.stack(counts).cpu()),a.output/"check.pt")
    h=(q[2:]-2*q[1:-1]+q[:-2]).abs().rad2deg()
    cost=torch.where(h<1,.5*h*h,h-.5).mean(-1)
    mask=torch.stack(reset)
    usable=~(mask[2:]|mask[1:-1]|mask[:-2])
    error=(cost-torch.stack(ts)[2:])[usable].abs().max()
    vals=torch.stack(terms).mean((0,1))
    out=dict(terms=vals.tolist(),raw=float(torch.stack(ts).mean()),first_error=float(torch.stack(deltas).max()),formula_error=float(error),weighted_error=float(torch.stack(reward_err).max()),counts=torch.stack(counts).sum(0).tolist(),std=float(policy.std.mean()))
    out['weight']=.03*out['terms'][0]/out['raw']
    print('CALIBRATED',out,flush=True)
    assert out['first_error']<1e-5 and out['formula_error']<.0001 and out['weighted_error']<1e-5
    assert out['counts'][2]>100 and out['weight']>0
    (a.output/'calibration.json').write_text(json.dumps(out))
wrapped.close()
os._exit(0)
