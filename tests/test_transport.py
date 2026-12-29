import torch
import numpy as np
from scipy.spatial.transform import Rotation
from dexfly_training.hoi.system0_v1.transport import components, mask_future
from dexfly_training.hoi.system0_v1.transport_motion import smooth, sample
from dexfly_training.hoi.system0_v1.sonic_reference import pack_reference, unpack_reference


def test_adverse_states():
    anchor = torch.tensor([[0.,0,0,0,0,0,1]]).repeat(7,1)
    pose = anchor.clone()
    pose[1,0] = .04
    v = components(torch.tensor([1.,1,1,1,1,1,2]), torch.arange(7)!=2,
                   pose, anchor, torch.arange(7)!=5,
                   (torch.arange(7)!=3)*.1, (torch.arange(7)==4)*.02)
    assert v[0,11] == v[6,11] == 14
    assert v[2,7] == 6 and v[2,11] == v[3,11] == v[5,11] == 0
    assert 0 < v[4,11] < 1 < v[1,11] < 8


def test_selective_mask():
    f = torch.ones(2,4,61)
    x = pack_reference(f, f.bool(), torch.ones(2,4))
    y = mask_future(x,4,1.,torch.tensor([78,78]),torch.tensor([True,False]))
    _,m,_ = unpack_reference(y,4)
    assert torch.equal(y[1],x[1])
    assert m[0,0].all() and not m[0,1:,55:].any()
    assert m[0,2,:55].all() and m[0,3,:22].all() and not m[0,3,22:].any()


def test_paths():
    for kind in range(5):
        lift = (smooth(36)[:,None]*[0.,0.,.25],np.zeros((36,3)))
        x,q,o,r,d = sample(np.random.default_rng(kind),kind,.25,np.zeros(3),
                           np.array([0.,0.,.1]),Rotation.identity(),lift,high=True)
        assert len(x)==186 and np.allclose(x[-30:],x[-1])
        assert np.allclose(x-o,r.apply([0.,0.,.1]))
        assert np.all(np.array(d['speed']) <= [.7,3,150,600])


def test_minimal_transport():
    from dexfly_training.hoi.system0_v1.transport import retention
    v = torch.zeros(5, 12)
    v[:, :2] = 1
    v[:, 8] = .02
    v[1, 2] = .02
    v[2, 1] = 0
    v[3, 8] = 0
    v[4, 0] = 0
    torch.testing.assert_close(retention(v), torch.tensor([1., .75+.25/np.e, 0., 0., 0.]))


def test_minimal_load():
    from types import SimpleNamespace as NS
    from dexfly_training.hoi.system0_v1.transport import begin_load, end_load
    from dexfly_training.hoi.robots.constants import HAND_JOINT_SUFFIXES
    import pytest
    limits = torch.zeros(2, 22)
    force = torch.zeros_like(limits)
    view = NS(get_dof_max_forces=lambda: limits, get_dof_projected_joint_forces=lambda: force)
    robot = NS(root_physx_view=view, joint_names=["right_"+s for s in HAND_JOINT_SUFFIXES],
               write_joint_effort_limit_to_sim=lambda cap, joint_ids: limits.copy_(cap))
    cmd = NS(robot=robot, hand_ids=list(range(22)))
    env = NS(command_manager=NS(get_term=lambda name: cmd), device="cpu", num_envs=2,
             cfg=NS(decimation=8), sim=NS(step=lambda: None))
    begin_load(env)
    assert limits.min() > 0 and limits.max() == 3.3
    for i in range(8):
        force[1].fill_((-1)**i)
        env.sim.step()
    torch.testing.assert_close(end_load(env), torch.tensor([0., 22.]))
    begin_load(env)
    with pytest.raises(RuntimeError):
        end_load(env)
