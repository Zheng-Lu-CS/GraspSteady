import os,pathlib
src=pathlib.Path(os.environ['S'])/'teacher_train.py'
__package__='dexfly_training'
__file__=str(src)
code=src.read_text()
key='    runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=False)'
assert code.count(key)==1
hook='evaluate.py' if os.getenv('CHECKPOINT') else 'monitor.py'
exec(compile(code.replace(key,f'    exec(compile(Path("{hook}").read_text(),"{hook}","exec"))'),str(src),'exec'))
