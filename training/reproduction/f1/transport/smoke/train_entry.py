"""Train via the release runner. Keep stage counters separate from the source checkpoint."""
import os,pathlib
src=pathlib.Path(os.environ['S'])/'teacher_train.py'
__package__='dexfly_training'
__file__=str(src)
code=src.read_text()
key='    runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=False)'
assert code.count(key)==1
code=code.replace(key,'    exec(compile(Path("train_hook.py").read_text(),"train_hook.py","exec"))\n'+key)
code=code.replace('    env = gym.make','    cfg.scene.env_spacing=2.5\n    env = gym.make')
exec(compile(code,str(src),'exec'))
