# DexFly reproduction

An independent study of dexterous grasping with the 22-joint Sharpa hand. We investigate how reference smoothing, reset timing, actuator delay and a finger-motion penalty affect grasp retention during transport.

This repository contains our changes to [DexFly](https://github.com/gcfy63821/dexfly-code/tree/39290e4d8add50d068154521ce1e84b69640b309), experiment recipes and aggregate measurements. The preparation script assembles the working tree from a pinned upstream revision. This is an unofficial research release.

## Findings

Across 2,560 matched high-intensity transport trials per model, separating the smoothing history from delayed commands reduced measured oscillation during transport. Adding a penalty on second differences further reduced oscillation in the four non-thumb fingers. It also reduced valid grasp retention by 3.79 percentage points relative to the repaired controller.

| Teacher after 200 updates | Lift | Valid hold | Thumb RMS | Other fingers RMS |
|---|---:|---:|---:|---:|
| A · original controller | 80.20% | 65.86% | 0.323° | 0.298° |
| B · independent filter and reset fix | 78.32% | 63.32% | 0.293° | 0.270° |
| C · B plus joint-motion penalty | 77.23% | 59.53% | 0.284° | 0.244° |

The extra penalty showed no clear thumb benefit among the 1,141 trials where all three policies held the object. These are simulation results from one training run per condition. [Evaluation protocol and tables](results/README.md)

## Quick start

Use Linux, Git with sparse checkout support, Bash and Python 3.11. The following commands prepare a separate working tree and run the CPU research tests. They do not start simulation or training.

```bash
git clone https://github.com/Zheng-Lu-CS/dexfly-reproduction.git
cd dexfly-reproduction
bash scripts/prepare.sh ../dexfly-code-stage2
cd ../dexfly-code-stage2
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' osqp
PYTHONPATH=src python -m pytest -q tests/test_{f1_reference,finger_control,lift_progress,transport}.py
```

Set DEXFLY_UPSTREAM to an existing local clone to reuse it. The preparation script requires a new destination and checks out upstream commit `39290e4d8add50d068154521ce1e84b69640b309`. The changes appear as local files in the assembled checkout. Record the commit of this reproduction repository separately.

## Code map

| Topic | Start here |
|---|---|
| F1 constrained smoothing of converted references | [f1_limits.py](src/dexfly_training/f1_limits.py) |
| Stage 1 training, reset ablations and lift rewards | [Teacher](src/dexfly_training/teacher_train.py) · [Recipes](training/reproduction/f1/) |
| Stage 2 wrist trajectories and rewards | [Motion](src/dexfly_training/hoi/system0_v1/transport_motion.py) · [Transport](src/dexfly_training/hoi/system0_v1/transport.py) |
| Filter history, delay and reset-aware differences | [Controller](src/dexfly_training/hoi/system0_v1/finger_control.py) · [Tests](tests/test_finger_control.py) |
| Paired evaluation and replay export | [Control experiment](training/reproduction/f1/transport/jitter/) · [Aggregate CSVs](results/) |

## Reproduction boundary

Follow the [upstream setup](https://github.com/gcfy63821/dexfly-code/blob/39290e4d8add50d068154521ce1e84b69640b309/docs/SETUP.md) for Isaac Sim, Isaac Lab and reference conversion. The F1 experiment used 2,954 prepared configurations. The Stage 2 policies started from our Stage 1 Reward B teacher after 1,200 updates. This checkpoint is distinct from the public DexFly student weights.

The shell recipes preserve the original run layout and GPU assignments. Adapt them in fresh runtime directories before use. They depend on externally prepared references, object models, allocation lists, calibration files and checkpoints. The repository does not include those inputs, raw rollouts or generated viewer assets. The recipes alone cannot recreate the original training environment. See [runtime conventions](training/reproduction/f1/README.md).

## Attribution

Built on [DexFly](https://ruoqu.cc/dexfly/) and its Dex-X Lab training code. Upstream source files in this distribution have been modified for these experiments. See the [MIT license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Obtain datasets, robot assets, weights and simulator software separately under their respective terms.
