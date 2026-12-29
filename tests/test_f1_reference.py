import numpy as np
import torch
from dexfly_training.hoi.system0_v1.spatial_augmentation import (
    near, select_continuous_yaw, transform_wrist
)
from dexfly_training.hoi.system0_v1.geometry import intrinsic_xyz_quaternion


def test_continuity_at_pi():
    wrist = torch.zeros(1, 4, 6)
    wrist[0, :, 3] = torch.tensor([3.10, 3.13, -3.12, -3.10])
    yaw, anchor = select_continuous_yaw(wrist, torch.tensor([0.2]), 1.57, 0.2)
    ref = transform_wrist(wrist, wrist[..., :3], wrist[..., :3], yaw[:, None].expand(-1, 4))
    angles = near(ref[..., 3:], anchor[:, None])
    assert angles.diff(dim=1).abs().max() < 0.2
    a = intrinsic_xyz_quaternion(angles)
    b = intrinsic_xyz_quaternion(ref[..., 3:])
    torch.testing.assert_close((a * b).sum(-1).abs(), torch.ones(1, 4))


def test_bounded_smoothing_preserves_feasible_close():
    from dexfly_training.f1_limits import constrained
    eye = np.eye(31)
    d = np.diff(eye, 2, axis=0)
    x = np.zeros((31, 2))
    x[10, 0] = 1.4
    out = constrained(eye + 24 * d.T @ d, x, np.array([[0., 1.], [0., 1.]]),
                      (15, np.array([0.8, -0.2])))
    assert out.min() >= 0 and out.max() <= 1
    np.testing.assert_allclose(out[15], [0.8, 0], atol=1e-6)
