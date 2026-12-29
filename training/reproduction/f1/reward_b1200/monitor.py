from pathlib import Path
import time
assert runner.current_learning_iteration == runner.alg.completed_updates == 300
saved = torch.load(a.resume,map_location="cpu",weights_only=False)
assert saved["sonic_completed_updates"] == 300
for key,val in runner.alg.policy.state_dict().items():
    assert torch.equal(val.cpu(),saved["model_state_dict"][key]), key
for opt,key in [(runner.alg.optimizer,"optimizer_state_dict"),(runner.alg.critic_optimizer,"critic_optimizer_state_dict")]:
    got=opt.state_dict()
    assert got["param_groups"] == saved[key]["param_groups"]
    assert got["state"].keys() == saved[key]["state"].keys() and got["state"]
    for i,vals in got["state"].items():
        for name,v in vals.items():
            assert torch.equal(torch.as_tensor(v).cpu(),torch.as_tensor(saved[key]["state"][i][name]).cpu()), (i,name)
assert stage["object_reward_mode"]=="lift_progress"
assert stage["wrist_offset"]["curriculum_offset_steps"]==9600
print(f"RESUME_OK rank={rank} update=300 model+stats+optimizers+curriculum",flush=True)
del saved,got
import time,math
original_step=wrapped.step
samples=[]
def record_step(actions):
    result=original_step(actions)
    omega=env.scene["object"].data.root_ang_vel_w.norm(dim=-1)
    samples.append(torch.stack([result[1].mean(),omega.max(),(omega>50).float().mean(),(actions.abs()>1).float().mean()]))
    return result
wrapped.step=record_step
original_update=runner.alg.update
def monitored_update():
    values=torch.stack(samples)
    samples.clear()
    metrics=original_update()
    row=dict(update=runner.current_learning_iteration,ts=time.time(),reward=float(values[:,0].mean()),omega=float(values[:,1].max()),omega50=float(values[:,2].mean()),action_clip=float(values[:,3].mean()))
    monitored_update.i+=1
    row['update']=monitored_update.i
    row.update({k:float(v) for k,v in metrics.items()})
    with (a.output/'metrics.jsonl').open('a') as fp:
        fp.write(json.dumps(row,allow_nan=False)+'\n')
    return metrics
monitored_update.i=300
runner.alg.update=monitored_update
original_log=runner.log
if rank==0:
    def log_update(data):
        original_log(data)
        n=data['it']+1
        if n%50==0:
            runner.save(str(a.output/f'update_{n}.pt'))
    runner.log=log_update
    runner.save_interval=1000000
original_act=runner.alg.act
def guarded_act(*args,**kwargs):
    if monitored_update.i==600:
        while not Path("continue_600").exists():
            time.sleep(3)
    return original_act(*args,**kwargs)
runner.alg.act=guarded_act
runner.learn(num_learning_iterations=a.iterations,init_at_random_ep_len=False)
