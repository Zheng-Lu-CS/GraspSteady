"""Reproducible SE(3) transport after F1 CLOSE. Durations in 30 Hz frames."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

CLOSE, LIFT, MOVE, HOLD = 80, 36, 120, 30
END = CLOSE + LIFT + MOVE + HOLD
PROBS = [.15, .20, .25, .25, .15]


def smooth(n):
    t = np.arange(1, n + 1) / n
    return t**3 * (10 - 15*t + 6*t*t)


def speeds(x, q):
    v = np.diff(x, axis=0)*30
    w = (q[1:] * q[:-1].inv()).as_rotvec()*30
    def maximum(a):
        return float(np.linalg.norm(a, axis=-1).max())
    return [maximum(v), maximum(30*np.diff(v, axis=0)),
            np.degrees(maximum(w)), np.degrees(maximum(30*np.diff(w, axis=0)))]


def sample(rng, kind, height, pivot, palm, q, lift, strength=1., high=False):
    """Return wrist and object transforms. Reject trajectories outside the wrist envelope."""
    assert 0 <= strength <= 1 and 0 <= kind < 5
    caps = np.array([.4, 1.5, 90., 360.]) + strength*np.array([.3, 1.5, 60., 240.])
    for trial in range(800):
        steps = int(rng.integers(2, 5)) if kind == 4 else 1
        phi = rng.uniform(-np.pi, np.pi)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        dist = rng.uniform(.27 if high else .05, .25+.2*strength)
        angle = rng.uniform(65 if high else 15, 60+60*strength)
        if kind == 4:
            dist *= 2/steps
            angle *= 2/steps
        if kind in (0, 2):
            dist = 0.
        if kind in (0, 1):
            angle = 0.
        vec = dist*np.array([np.cos(phi), np.sin(phi), 0.])
        rv = np.radians(angle)*axis
        # Choose a duration independently of distance, then enforce coupled wrist limits.
        n = int(rng.integers(24, min(62, MOVE//steps)+1))
        pulse = smooth(n)
        s = np.concatenate([pulse if j%2 == 0 else 1-pulse for j in range(steps)])
        s = np.pad(s, (0, MOVE+HOLD-len(s)), mode='edge')[:, None]
        disp = np.vstack((lift[0], s*vec+[0, 0, height]))
        r = Rot.from_rotvec(np.vstack((lift[1], s*rv)))
        obj = pivot+disp
        pos = obj+r.apply(palm-pivot)
        rot = r*q
        e = rot.as_euler('XYZ')
        if (np.max(abs(pos-[0,0,.2])) > .97 or np.max(abs(e[:,1])) > 1.34 or
                abs(np.diff(np.vstack([q.as_euler('XYZ'), e]), axis=0)).max() > .145):
            continue
        peak = speeds(np.vstack([palm,pos]), Rot.concatenate([q,rot]))
        if np.any(peak > caps):
            continue
        return pos, rot, obj, r, dict(j=int(kind), H=height, trial=trial, segments=steps,
            segment_frames=n, v=vec.tolist(), rot=rv.tolist(), speed=peak)
    raise ValueError(f'No feasible wrist path for motion {kind}')


def refresh(cmd, ids, options):
    """Sample once per reset. Each environment has its own reference tensor row.

    Relative hand/object pose and q are frozen after CLOSE. Only absolute wrist
    and object transforms change. The SONIC adapter reads live palm transforms.
    """
    from pathlib import Path
    import torch
    if not hasattr(cmd, 'transport_hidden'):
        if not (cmd.valid_steps == END+1).all() or not torch.equal(
            cmd.env_episode, torch.arange(len(cmd.episodes), device=cmd.device)
        ):
            raise ValueError("Transport requires one prepared 267-frame row per environment")
        cmd.transport_hidden = torch.zeros(cmd.num_envs, dtype=torch.bool, device=cmd.device)
        cmd.transport_index = np.zeros(cmd.num_envs, dtype=int)
        cmd.transport_meta = {}
        cmd.transport_template = (
            cmd.ref_wrist[:, CLOSE].cpu().numpy().astype(float),
            cmd.ref_object_pos[:, CLOSE:CLOSE+LIFT+1].cpu().numpy().astype(float),
            cmd.ref_object_quat[:, CLOSE:CLOSE+LIFT+1].cpu().numpy().astype(float))
        cmd.transport_shapes = {}
    cmd.transport_hidden[ids] = torch.rand(len(ids), device=cmd.device) < options.get('dropout', 0.)
    if not options.get('online'):
        return
    probability = options.get('high_probability')
    if probability is not None and not 0 <= probability <= 1:
        raise ValueError("Invalid high_probability")
    import time
    t0 = time.monotonic()
    batch = []
    wrist, objects, quats = cmd.transport_template
    for i in ids.tolist():
        path = Path(cmd.cfg.sequences[i]).with_suffix('.support.npy')
        if path not in cmd.transport_shapes:
            cmd.transport_shapes[path] = np.load(path)
        pts = cmd.transport_shapes[path]
        seed = (int(cmd._env.cfg.seed), int(i), int(cmd.transport_index[i]))
        rng = np.random.default_rng(seed)
        strength = float(options.get('strength', 1.))
        if probability is not None:
            strength = float(rng.random() < probability)
        # F79→80 already exceeds the normal angular speed cap for this F1 clip.
        # Retain the measured incoming velocity on the high envelope only.
        if Path(cmd.cfg.sequences[i]).stem in options.get("high_only_stems", []):
            strength = 1.
        o = objects[i, 0]
        palm = wrist[i, :3]+[0,0,.2]
        hq = Rot.from_euler('XYZ', wrist[i, 3:])
        oq = Rot.from_quat(quats[i][:, [1,2,3,0]])
        lift_rot = (oq[1:]*oq[0].inv()).as_rotvec()
        kind = int(rng.choice(5, p=PROBS))
        for attempt in range(64):
            height = rng.uniform(.05, .20+.15*strength)
            lift = objects[i, 1:]-o
            lift[:, 2] += (height-lift[-1, 2])*smooth(LIFT)
            try:
                wp, wr, op, r, meta = sample(rng, kind, height, o, palm, hq, (lift,lift_rot), strength)
            except ValueError as exc:
                if "No feasible wrist path" not in str(exc):
                    raise
                continue
            # Convex support of both meshes at CLOSE, offset from the object origin.
            zmin = (r[LIFT-1:].as_matrix()[:, 2, :] @ pts.T).min(1)+op[LIFT-1:,2]
            if zmin.min() >= .012:
                break
        else:
            raise ValueError(f'No table-safe path for {i}')
        cmd.transport_index[i] += 1
        cmd.transport_meta[i] = dict(meta, seed=seed, strength=strength, retries=attempt, clearance=float(zmin.min()))
        batch.append(np.c_[wp-[0,0,.2], wr.as_euler('XYZ'), op, (r*oq[0]).as_quat()[:,[3,0,1,2]]])
    values = torch.as_tensor(np.stack(batch), device=cmd.device, dtype=cmd.ref_wrist.dtype)
    sl = slice(CLOSE+1, None)
    cmd.ref_wrist[ids, sl] = values[..., :6]
    cmd.ref_object_pos[ids, sl] = values[..., 6:9]
    cmd.ref_object_quat[ids, sl] = values[..., 9:]
    dz = values[:, :, 8]-cmd.ref_object_pos[ids, 0, 2, None]
    cmd.target_lift[ids] = dz[:, LIFT-1]
    cmd.ref_phase[ids, sl] = torch.where(dz > .02, 2, 1).long()
    cmd.ref_phase[ids, CLOSE+LIFT:] = 3
    if options.get("log_resets"):
        import json, os
        log = getattr(cmd, "transport_log", None)
        if log is None:
            path = Path(os.environ["SHARPA_MIXED_REFERENCE_FILE"]).parent.parent / "resets.jsonl"
            log = cmd.transport_log = path.open("a", buffering=1)
        row = dict(step=int(cmd._env.common_step_counter), seconds=time.monotonic()-t0,
                   rows=[cmd.transport_meta[i] for i in ids.tolist()])
        print(json.dumps(row,allow_nan=False), file=log)
