import time, collections, numpy as np
from dexfly_training.hoi.system0_v1.sonic_distributed import state_max_difference
from dexfly_training.hoi.system0_v1.sonic_reference import unpack_reference
from dexfly_training.hoi.system0_v1.sonic_environment import sonic_actor_reference
alg=runner.alg
pol=alg.policy
base=torch.load(os.environ['INIT'],map_location='cpu',weights_only=False)
offset=int(os.environ.get('OFFSET',0))
assert offset+a.iterations<=200 and (offset%10==0)
assert base['sonic_completed_updates']==(offset or 1200)
weight=float(env.cfg.transport.get('jitter_weight',0))
assert env.reward_manager.active_terms==['transport_task','transport_load']+(['transport_jitter'] if weight else [])
assert env.cfg.independent_finger_filter
jitter_stats=[]
assert env.cfg.events.object_com.params["offset_m"]==0.
assert env.cfg.decimation==8 and abs(env.physics_dt-1/240)<1e-9
assert env.max_episode_length>=267 and cmd.valid_steps.min()==267 and cmd.valid_steps.max()==267
assert torch.equal(cmd.env_episode,torch.arange(env.num_envs,device=env.device))
assert env.cfg.sim.physx.max_position_iteration_count==32
assert cmd.time_step.max()<=80
if offset:
    for key in ('reference_mean','reference_std'):
        runner.policy_cfg['sonic'][key]=base['sonic_config'][key]
    runner.load(os.environ['INIT'],load_optimizer=True,map_location=a.device)
    assert runner.current_learning_iteration==alg.completed_updates==offset
    for opt,name in [(alg.optimizer,'optimizer_state_dict'),(alg.critic_optimizer,'critic_optimizer_state_dict')]:
        got=opt.state_dict()
        assert got['param_groups']==base[name]['param_groups'] and got['state'].keys()==base[name]['state'].keys()
        for i,vals in got['state'].items():
            assert all(torch.equal(v.cpu(),base[name]['state'][i][k]) for k,v in vals.items())
else:
    init_val={k:v.clone() for k,v in pol.release_value_normalizer.state_dict().items()}
    pol.load_state_dict(base['model_state_dict'],strict=True)
for k,v in pol.state_dict().items():assert torch.equal(v.cpu(),base['model_state_dict'][k]),k
for k in ['mean','std']:
    env.sonic_bank[k].copy_(getattr(pol.actor,'reference_'+k))
    sonic['reference_'+k]=env.sonic_bank[k].cpu().tolist()
    runner.policy_cfg['sonic']['reference_'+k]=sonic['reference_'+k]
metadata['stage']['sonic']=sonic
(params/'hand_motion.json').write_text(json.dumps(metadata,indent=2))
pol.eval()
with torch.no_grad():
    ob=wrapped.get_observations()
    before=pol.act_inference(ob).clone()
    if not offset:
        pol.release_value_normalizer.load_state_dict(init_val)
        torch.nn.init.zeros_(pol.critic[-1].weight)
        torch.nn.init.zeros_(pol.critic[-1].bias)
        assert not alg.optimizer.state and not alg.critic_optimizer.state
    delta=(pol.act_inference(ob)-before).abs().max()
    assert delta<=1e-5 and torch.isfinite(before).all()
    assert pol.evaluate(ob).isfinite().all()
    for nm,normal,x in [('actor',pol.actor_obs_normalizer,pol.get_actor_obs(ob)),('critic',pol.critic_obs_normalizer,pol.get_critic_obs(ob))]:
        z=normal.stats(x[:,:normal.width])
        assert z.isfinite().all()
        np.savez(a.output/(nm+'_norm.npz'),quantiles=np.percentile(z.cpu().numpy(),[1,50,99],axis=0),clip=(z.abs()>10).float().mean(0).cpu().numpy())
    if world_size>1:assert state_max_difference(pol)<1e-6
print('READY',rank,offset,'delta',float(delta),env.max_episode_length,'lr',alg.learning_rate,flush=True)
del base
pol.train()
# Equal expected PPO exposure for repeated fixed scene slots, stratified resampling.
if world_size>1:
    freq=collections.Counter(global_allocated)
    prob=torch.tensor([1/freq[p] for p in allocated],device=a.device)
    def batches(n,epochs):
        st=alg.storage
        total=st.num_envs*st.num_transitions_per_env
        scaled=prob.repeat(st.num_transitions_per_env)
        cdf=(scaled.double()/scaled.double().sum()).cumsum(0)
        cols=[x.flatten(0,1) for x in (st.observations,st.actions,st.values,st.advantages,st.returns,st.actions_log_prob,st.mu,st.sigma)]
        for _ in range(epochs):
            picks=torch.searchsorted(cdf,(torch.arange(total,device=a.device,dtype=torch.double)+torch.rand(total,device=a.device))/total)
            for ix in picks[torch.randperm(total,device=a.device)].chunk(n):
                yield (*(x[ix] for x in cols),(None,None),None)
    alg.storage.mini_batch_generator=batches
if os.getenv('PROBE'):
    env.cfg.transport['dropout']=.5
    policy=pol
    pol.eval()
    exec(compile(Path('probe.py').read_text(),'probe.py','exec'))
    env.cfg.transport['dropout']=0.
    pol.train()
    wrapped.reset()
original_step=wrapped.step
orig_update=alg.update
samples=[]
grad=[]
old_clip=torch.nn.utils.clip_grad_norm_
def monitor_grad(pars,*args,**kwargs):
    v=old_clip(pars,*args,**kwargs)
    grad.append(v.detach())
    return v
torch.nn.utils.clip_grad_norm_=monitor_grad
clock=time.monotonic()
ref0=cmd.ref_wrist[:,:81].clone()
def step_train(action):
    frame=cmd.time_step.clone()+1
    mu=alg.policy.action_mean.detach()
    hand=env.action_manager.get_term('hand')
    pending=hand._reset_pending.clone()
    start_q=cmd.robot.data.joint_pos[:,cmd.hand_ids].clone()
    delay=hand._delay_steps.clone()
    result=original_step(action)
    done=result[2].reshape(-1).bool()
    assert torch.equal(env.v1_anchor_valid,(frame>80)&~done)
    values=env.transport_values
    terms=env.reward_manager._step_reward
    reset_delta=torch.where((pending & (delay>0) & ~done)[:,None],(hand._processed_actions-start_q).abs(),0).max()
    raw=env.jitter_raw
    error=(terms[:,2]+weight*raw).abs().max() if weight else torch.zeros_like(reset_delta)
    jitter_stats.append(torch.stack([raw.mean(),reset_delta,error,pending.sum(),torch.where(pending,raw,0).max()]))
    cmax=env.transport_counts.amax()
    if not torch.isfinite(values).all() or not torch.isfinite(terms).all() or cmax>=64:
        bad=(~torch.isfinite(values).all(1))|(~torch.isfinite(terms).all(1))|(env.transport_counts.amax(1)>=64)
        data=dict(index=torch.where(bad)[0],values=values[bad],terms=terms[bad],count=env.transport_counts[bad],frame=frame[bad],action=action[bad],root=env.scene["object"].data.root_state_w[bad])
        torch.save({k:v.cpu() for k,v in data.items()},a.output/f'event_{env.common_step_counter}.pt')
        print('EVENT',rank,alg.completed_updates,env.common_step_counter,int(cmax),torch.where(bad)[0].tolist(),flush=True)
        if not torch.isfinite(values).all():raise FloatingPointError("nonfinite transport state")
        if not torch.isfinite(terms).all():raise FloatingPointError("nonfinite reward")
        if cmax>=192:raise OverflowError("contact diagnostic capacity")
    samples.append(torch.stack([frame,terms[:,0],terms[:,1],done,values[:,8],values[:,9],
                    (mu.abs()>1).float().mean(-1),values[:,1],values[:,2],values[:,3]],1).clone())
    return result
wrapped.step=step_train
def update_train():
    global clock
    st=alg.storage
    n=alg.completed_updates+1
    a0=st.returns-st.values
    ev=1-a0.var()/st.returns.var().clamp_min(1e-9)
    x=torch.stack(samples);samples.clear()
    assert len(x)==32 and torch.equal(cmd.ref_wrist[:,:81],ref0)
    assert x[:,:,1][x[:,:,0]<=80].abs().sum()==0 and x[:,:,2].max()<=0
    assert torch.isfinite(a0).all()
    controls=pol.actor.control[-1].weight.detach().clone()
    record=torch.cat([x,a0,st.values,st.returns],-1).cpu().numpy()
    stats=orig_update()
    change=float((pol.actor.control[-1].weight-controls).abs().max())
    g=torch.stack(grad).reshape(-1,2);grad.clear()
    assert change>0 and g.isfinite().all() and g[:,0].max()>0
    row=dict(update=n,ts=time.time(),seconds=time.monotonic()-clock,positive=float(x[:,:,1].mean()),cost=-float(x[:,:,2].mean()),explained=float(ev),ga=float(g[:,0].mean()),gc=float(g[:,1].mean()),change=change,done=int(x[:,:,3].sum()),mem=torch.cuda.max_memory_allocated(),**{k:float(v) for k,v in stats.items() if 'latent_dim_' not in k})
    js=torch.stack(jitter_stats);jitter_stats.clear()
    assert torch.isfinite(js).all() and js[:,[1,2,4]].abs().max()<1e-5
    row.update(jitter=float(js[:,0].mean()),penalty=float(js[:,0].mean())*weight,
               reset_error=float(js[:,1].max()),penalty_error=float(js[:,2].max()),resets=int(js[:,3].sum()))
    for k,(lo,hi) in enumerate([(1,56),(57,80),(81,116),(117,236),(237,266)]):
        sel=(x[:,:,0]>=lo)&(x[:,:,0]<=hi)
        row['gae'+str(k)]=float(a0[sel].mean()) if sel.any() else 0.
    if n in (1,10,11,20,50,100,150,200):
        with torch.no_grad():
            o=st.observations.flatten(0,1)
            for label,norm,z in [('actor',pol.actor_obs_normalizer,pol.get_actor_obs(o)),('critic',pol.critic_obs_normalizer,pol.get_critic_obs(o))]:
                raw=norm.stats(z[::8,:norm.width])
                assert raw.isfinite().all()
                row[label+'_clip']=float((raw.abs()>10).float().mean())
                np.savez(a.output/f'{label}_{n}.npz',quantiles=np.percentile(raw.cpu().numpy(),[1,50,99],axis=0),clip=(raw.abs()>10).float().mean(0).cpu().numpy())
    if world_size>1 and n in [1,10,20,50,100,150,200]:
        row['sync']=state_max_difference(pol)
        assert row['sync']<1e-6
    if n==1 or n%10==0:
        view=cmd.robot.root_physx_view
        lim=view.get_dof_max_forces()[:,cmd.hand_ids]
        assert torch.equal(lim.cpu(),torch.tensor(np.load(Path(os.environ['M'])/'cal0/params.npz')['limits'][0]).expand_as(lim))
        masses=env.scene['object'].root_physx_view.get_masses().cpu()
        row.update(mass_min=float(masses.min()),mass_max=float(masses.max()))
        if hasattr(env.action_manager.get_term('hand'),'_delay_steps'):
            row['delay_max']=int(env.action_manager.get_term('hand')._delay_steps.max())
        print('S2',rank,n,row['positive'],row['cost'],row['ga'],row['gc'],flush=True)
    with (a.output/'metrics.jsonl').open('a') as fp:print(json.dumps(row,allow_nan=False),file=fp)
    with (a.output/'phase.f32').open('ab') as fp:record.astype('f').tofile(fp)
    clock=time.monotonic()
    return stats
alg.update=update_train
runner.save_interval=100000
if rank==0:
    original_log=runner.log
    def log_update(data):
        original_log(data)
        n=data['it']+1
        if n%10==0:
            runner.save(str(a.output/f'update_{n}.pt'))
    runner.log=log_update
