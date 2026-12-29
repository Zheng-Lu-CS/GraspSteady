import torch
from dexfly_training.hoi.system0_v1.finger_control import filtered_target, JointHistory


def test_delay_is_shift_of_single_bounded_filter():
    q = torch.full((4,22), .1)
    previous = torch.full_like(q, 91.)
    queue = torch.full((4,4,22), -40.)
    delay = torch.arange(4)
    bounds = torch.tensor([[-1.,1.]]*22)
    history = [[.1]*4 for _ in range(4)]
    for n in range(70):
        reset = torch.tensor([n==0, n in (0,31), n in (0,32), n in (0,33)])
        q.fill_(.1 if n==0 else -.8)
        for i in range(4):
            if reset[i]:
                history[i] = [float(q[i,0])]*4
            history[i].append(max(-1.,min(1.,.6*history[i][-1]+.4*(n%7-3))))
        actual = filtered_target(torch.full_like(q, n%7-3), q, previous, reset, .4, bounds, queue, delay)
        for i in range(4):
            assert torch.allclose(actual[i], torch.full_like(q[i], history[i][-1-i]), atol=1e-6)


def test_huber_local_history_and_rollout_boundary():
    q=torch.zeros(2,22)
    h=JointHistory(q)
    for n in range(35):
        q.fill_(0.)
        if n==32:
            q[:,0]=torch.deg2rad(torch.tensor(2.))
        loss=h.advance(q,torch.tensor([n==0,n in (0,32)]))
        if n==32:
            assert torch.allclose(loss,torch.tensor([1.5/22,0.]))
        if n==33:
            assert torch.allclose(loss,torch.tensor([3.5/22,0.]))
        if n==34:
            assert torch.allclose(loss,torch.tensor([1.5/22,1.5/22]))


def test_monotonic_ramp_and_zero_delay():
    z=torch.zeros(2,22)
    prev=z.clone()
    hist=JointHistory(z)
    for n in range(20):
        raw=z+n*.01
        start=torch.tensor([n==0]*2)
        out=filtered_target(raw,z,prev,start,1.,torch.tensor([[-1.,1.]]*22))
        assert torch.equal(raw,out)
        assert hist.advance(raw,start).max()<1.e-8
