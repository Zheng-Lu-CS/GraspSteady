"""Independent command filter and FIFO, with per-environment reset."""
import math
import torch


def filtered_target(raw, q, previous, pending, alpha, bounds, queue=None, delay=None):
    start = pending[:, None]
    seed = torch.where(start, q, previous)
    target = (alpha * raw + (1 - alpha) * seed).clamp(bounds[:, 0], bounds[:, 1])
    previous.copy_(target)
    if queue is None:
        return target
    # The command reset writes q after the action manager's reset. Seed here.
    queue[:, 1:] = torch.where(start[:, None], q[:, None], queue[:, :-1])
    queue[:, 0] = target
    return queue[torch.arange(len(q), device=q.device), delay]


class JointHistory:
    def __init__(self, q):
        self.last = torch.zeros_like(q)
        self.older = torch.zeros_like(q)
        self.count = torch.zeros(len(q), dtype=torch.long, device=q.device)

    def advance(self, q, reset):
        self.count.masked_fill_(reset, 0)
        x = ((q - self.last) - (self.last - self.older)).abs() * (180 / math.pi)
        loss = torch.where(x < 1, 0.5 * x.square(), x - 0.5).mean(-1)
        loss.masked_fill_(self.count < 2, 0.)
        self.older.copy_(self.last)
        self.last.copy_(q)
        self.count.add_(1)
        return loss


def measure(env, cmd):
    q = cmd.robot.data.joint_pos[:, cmd.hand_ids]
    if not hasattr(env, "jitter_history"):
        env.jitter_history = JointHistory(q)
    env.jitter_raw = env.jitter_history.advance(q, env.finger_reset)


def jitter(env):
    return env.jitter_raw
