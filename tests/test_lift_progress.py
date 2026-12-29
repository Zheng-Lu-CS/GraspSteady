import torch
from dexfly_training.hoi.system0_v1.rewards import lift_progress_score


def test_credit_requires_actual_and_scheduled_lift():
    actual = torch.tensor([0., -.1, .06, .03, .08, .1, .2, .1])
    target = torch.tensor([.1, .1, 0., .05, .05, .1, .2, .1])
    valid = torch.tensor([True] * 7 + [False])
    score = lift_progress_score(actual, target, torch.ones_like(actual), valid)
    torch.testing.assert_close(score, torch.tensor([0., 0., 0., 4.2, 7., 14., 14., 0.]))


def test_mid_lift_reset_keeps_table_baseline_and_position_bonus():
    z0 = torch.tensor([.2, .4])
    z = z0 + .05
    score = lift_progress_score(z - z0, z - z0, torch.tensor([0., .5]), True)
    torch.testing.assert_close(score, torch.tensor([5., 6.]))


def test_bplus_hold_only():
    p = torch.tensor([.08, .08, .15])
    score = lift_progress_score(p, torch.full_like(p, .1), torch.ones_like(p), True,
                                torch.tensor([False, True, True]))
    torch.testing.assert_close(score, 14 * torch.tensor([.8, .512, 1.]))


def test_c_anchor_and_partial_reset():
    from dexfly_training.hoi.system0_v1.rewards import capture_anchor
    a = torch.zeros(3, 7)
    v = torch.zeros(3, dtype=torch.bool)
    capture_anchor(a, v, torch.ones_like(a), torch.tensor([79, 80, 128]))
    assert v.tolist() == [False, True, True]
    v[2] = False
    capture_anchor(a, v, a + 2, torch.tensor([80, 81, 91]))
    assert a[:, 0].tolist() == [2, 1, 3]


def test_c_gate_and_pose():
    from dexfly_training.hoi.system0_v1.rewards import stability_bonus
    a = torch.zeros(8, 7)
    a[:, 6] = 1
    p = a.clone()
    p[4, 0] = .03
    p[5, 5:] = torch.tensor([.258819, .9659258])
    p[6, 6] = -1
    f = torch.ones(8, 2)
    f[1, 0] = .5
    z = torch.full((8,), .10)
    target = z.clone()
    target[0] = 0
    z[2:4] = torch.tensor([0., .01])
    result = stability_bonus(z, target, p, a, f, torch.arange(8) < 7)
    torch.testing.assert_close(result, torch.tensor([0., 0., 0., 2., 2.426123, 2.426123, 4., 0.]))
