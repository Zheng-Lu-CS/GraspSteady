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
monitored_update.i=0
runner.alg.update=monitored_update
if rank==0:
    original_log=runner.log
    def log_update(data):
        original_log(data)
        n=data['it']+1
        if n%50==0:
            runner.save(str(a.output/f'update_{n}.pt'))
    runner.log=log_update
    runner.save_interval=1000000
runner.learn(num_learning_iterations=a.iterations,init_at_random_ep_len=False)
