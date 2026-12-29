"""F1 bounded temporal smoothing. Input directories contain hand_only manifests."""

import argparse
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import osqp
import scipy.sparse as sp
from scipy.spatial.transform import Rotation as R
from scipy.linalg import solve
from .hoi.deploy.cluster_student import REAL_LIMITS
from .hoi.robots.constants import hand_joint_names

tree = ET.parse(
    Path(__file__).resolve().parents[2]
    / "assets/sharpa_floating_v1/generated/right_sharpa_floating.urdf"
)
links = [
    l.get("name")
    for l in tree.findall("link")
    if l.find("visual/geometry/mesh") is not None
]


def arr(s):
    return np.fromstring(s, sep=" ")


def pose(x, root):
    return np.c_[x[:, :3], (root * R.from_rotvec(x[:, 3:6])).as_quat(), x[:, 6:]]


def fk(y, chain, bodies):
    F = {links[0]: (y[:, :3], R.from_quat(y[:, 3:7]))}
    for parent, child, p, r, k, axis in chain:
        v, w = F[parent]
        F[child] = (
            v + w.apply(p),
            w * R.from_quat(r) * R.from_rotvec(y[:, 7 + k, None] * axis),
        )
    return np.stack([F[n][0] for n in bodies], 1)


def constrained(Q, unbounded, limits, anchor=None):
    result = unbounded.copy()
    problem = osqp.OSQP()
    problem.setup(
        P=sp.csc_matrix(Q),
        q=np.zeros(len(Q)),
        A=sp.eye(len(Q), format="csc"),
        l=np.zeros(len(Q)),
        u=np.ones(len(Q)),
        eps_abs=1e-8,
        eps_rel=1e-8,
        polish=True,
        verbose=False,
        max_iter=12000,
    )
    for j, (lo, hi) in enumerate(limits):
        z = unbounded[:, j]
        lower = np.full(len(Q), lo)
        upper = np.full(len(Q), hi)
        if anchor is not None:
            frame, ref = anchor
            lower[frame] = upper[frame] = np.clip(ref[j], lo, hi)
        if (z >= lower).all() and (z <= upper).all():
            continue
        problem.update(q=-(Q @ z), l=lower, u=upper)
        r = problem.solve()
        if (
            r.info.status != "solved"
            or (r.x < lower - 1e-6).any()
            or (r.x > upper + 1e-6).any()
        ):
            raise ValueError(f"Bounded solve failed for joint {j}")
        result[:, j] = np.clip(r.x, lo, hi)
    return result


def convert_one(raw, baseline, dst):
    a = np.load(raw)
    names = list(a["joint_names"])
    bodies = list(a["body_names"])
    chain = []
    lim = np.zeros((22, 2))
    for j in tree.findall("joint"):
        parent = j.find("parent").get("link")
        if parent not in bodies:
            continue
        child = j.find("child").get("link")
        o = j.find("origin")
        k = -1
        axis = np.zeros(3)
        if j.get("type") != "fixed":
            k = names.index(j.get("name"))
            axis = arr(j.find("axis").get("xyz"))
            lim[k] = [float(j.find("limit").get(f)) for f in ["lower", "upper"]]
        chain.append(
            [
                parent,
                child,
                arr(o.get("xyz")).tolist(),
                R.from_euler("xyz", arr(o.get("rpy"))).as_quat().tolist(),
                k,
                axis.tolist(),
            ]
        )
    w = R.from_quat(a["root_quat_wxyz"][:, [1, 2, 3, 0]])
    root = w[0]
    rot = (root.inv() * w).as_rotvec()
    assert np.max(np.linalg.norm(rot, axis=1)) < np.pi - 0.01
    X = np.c_[a["root_pos_w"], rot, a["joint_pos"]]
    T = len(X)
    I = np.eye(T)
    D = np.diff(I, axis=0)
    E = np.diff(I, 2, axis=0)
    ref = fk(pose(X, root), chain, bodies)
    assert np.max(abs(ref - a["body_pos_w"])) < 1e-5
    tips = [j for j, n in enumerate(bodies) if "fingertip" in n]
    assert len(tips) == 5
    close = np.where(a["phase"] == "CLOSE")[0][-1]
    if names != hand_joint_names("right"):
        raise ValueError("Unexpected Sharpa joint order")
    bounds = REAL_LIMITS.astype(float)
    lim[:, 0] = np.maximum(lim[:, 0], bounds[:, 0])
    lim[:, 1] = np.minimum(lim[:, 1], bounds[:, 1])
    Q = I + D.T @ D + 24 * E.T @ E
    U = solve(Q, X, assume_a="pos")
    U[:, 6:] = constrained(Q, U[:, 6:], lim)
    diff = X[close] - U[close]
    mx = np.linalg.norm(
        fk(pose(U, root), chain, bodies)[close, tips] - ref[close, tips], axis=1
    ).max()
    alpha = max(0, 1 - 0.00095 / max(1e-12, mx))
    x = U + np.exp(-0.5 * ((np.arange(T) - close) / 2) ** 2)[:, None] * alpha * diff
    with np.load(baseline) as base:
        for key in ("joint_names", "timestamps_s", "phase", "object_pose"):
            if not np.array_equal(base[key], a[key]):
                raise ValueError(f"F1 baseline mismatch: {key}")
        target = base["joint_pos"][close]
        x[:, 6:] = constrained(Q, x[:, 6:], lim, (close, target))
        y = pose(x, root)
        y[:, :3] = base["root_pos_w"]
        y[:, 3:7] = base["root_quat_wxyz"][:, [1, 2, 3, 0]]
    v = fk(y, chain, bodies)
    err = np.linalg.norm(v[:, tips] - ref[:, tips], axis=-1) * 1000

    assert np.isfinite(y).all() and T == 141
    dst.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dst,
        root_pos_w=y[:, :3],
        root_quat_wxyz=y[:, [6, 3, 4, 5]],
        joint_pos=y[:, 7:],
        joint_vel=np.gradient(y[:, 7:], a["timestamps_s"], axis=0),
        joint_names=a["joint_names"],
        phase=a["phase"],
        timestamps_s=a["timestamps_s"],
        object_pose=a["object_pose"],
        body_pos_w=v,
        body_names=a["body_names"],
    )

    return float(err[close].max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads((args.raw / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "objects").symlink_to((args.raw / "objects").resolve())
    errors = {}
    for row in rows:
        p = Path(row["reference"])
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(p)
        errors[row["key"]] = convert_one(
            args.raw / p, args.baseline / p, args.output / p
        )
    (args.output / "close_mm.json").write_text(json.dumps(errors, indent=2))
    (args.output / "manifest.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
