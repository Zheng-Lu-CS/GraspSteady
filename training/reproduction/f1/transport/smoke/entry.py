import os,pathlib
src=pathlib.Path(os.environ['S'])/'teacher_train.py'
__package__='dexfly_training'
__file__=str(src)
code=src.read_text()
key='    runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=False)'
assert code.count(key)==1
assert '--iterations' in __import__('sys').argv
code=code.replace(key,'    exec(compile(Path("evaluate.py").read_text(),"evaluate.py","exec"))')
assert 'runner.learn(' not in code
exec(compile(code,str(src),'exec'))
