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
if os.getenv('ORIGINAL'):
    code=code.replace('evaluate.py','original.py').replace("    env = gym.make","""    cfg.sim.dt=1/240
    cfg.decimation=cfg.sim.render_interval=8
    cfg.sim.physx.max_position_iteration_count=32
    props=cfg.scene.robot.spawn.articulation_props
    props.solver_position_iteration_count=32
    props.solver_velocity_iteration_count=0
    env = gym.make""")
else:
    code=code.replace('evaluate.py','calibrate.py').replace("    env = gym.make","    cfg.scene.env_spacing=2.5\n    env = gym.make")
exec(compile(code,str(src),'exec'))
