# GraspSteady

**Can a dexterous hand move more smoothly without losing its grip?**

We study how a 22-joint Sharpa hand picks up objects and holds them through changes in wrist position and orientation. We measure finger oscillation alongside lift, sustained contact and object penetration in simulation.

Our experiments cover three parts of the control pipeline.

- **Reference motion.** We smooth joint trajectories under joint limits and check how far the fingertips move during closure.
- **Control.** We separate command filtering from actuator delay and initialize each delay queue from the measured joint pose at reset.
- **Learning.** We train PPO policies with and without a penalty on rapid changes in finger motion, then compare them on matched transport trials.

## Findings

Smoother fingers did not guarantee a steadier grasp. Across 2,560 high-intensity trials per policy, the motion penalty reduced oscillation in the four non-thumb fingers by 9.5% relative to the corrected controller. It also cost 97 valid holds. Of that net loss, 66 came from objects that were lifted but not retained.

| Teacher after 200 updates | Lift | Valid hold | Thumb RMS | Other fingers RMS |
|---|---:|---:|---:|---:|
| A · baseline controller | 80.20% | 65.86% | 0.323° | 0.298° |
| B · independent filter and reset fix | 78.32% | 63.32% | 0.293° | 0.270° |
| C · B plus joint-motion penalty | 77.23% | 59.53% | 0.284° | 0.244° |

The extra penalty showed no clear thumb benefit among the 1,141 trials where all three policies held the object. These are simulation results from one training run per condition. [Evaluation protocol and tables](results/README.md)

## Quick start

Use Linux, Git with sparse checkout support, Bash and Python 3.11. The following commands prepare a separate working tree and run the CPU research tests. They do not start simulation or training.

```bash
git clone https://github.com/Zheng-Lu-CS/GraspSteady.git
cd GraspSteady
bash scripts/prepare.sh ../graspsteady-work
cd ../graspsteady-work
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' osqp
PYTHONPATH=src python -m pytest -q tests/test_{f1_reference,finger_control,lift_progress,transport}.py
```

Set GRASPSTEADY_UPSTREAM to an existing local clone to reuse it. The preparation script requires a new destination and checks out upstream commit `39290e4d8add50d068154521ce1e84b69640b309`. The changes appear as local files in the assembled checkout. Record the GraspSteady commit separately.

## Code map

| Topic | Start here |
|---|---|
| F1 constrained smoothing of converted references | [f1_limits.py](src/dexfly_training/f1_limits.py) |
| Stage 1 training, reset ablations and lift rewards | [Teacher](src/dexfly_training/teacher_train.py) · [Recipes](training/experiments/f1/) |
| Stage 2 wrist trajectories and rewards | [Motion](src/dexfly_training/hoi/system0_v1/transport_motion.py) · [Transport](src/dexfly_training/hoi/system0_v1/transport.py) |
| Filter history, delay and reset-aware differences | [Controller](src/dexfly_training/hoi/system0_v1/finger_control.py) · [Tests](tests/test_finger_control.py) |
| Paired evaluation and replay export | [Control experiment](training/experiments/f1/transport/jitter/) · [Aggregate CSVs](results/) |

## Training inputs and scope

Follow the [upstream setup](https://github.com/gcfy63821/dexfly-code/blob/39290e4d8add50d068154521ce1e84b69640b309/docs/SETUP.md) for Isaac Sim, Isaac Lab and reference conversion. The F1 experiment used 2,954 prepared configurations. The Stage 2 policies started from our Stage 1 Reward B teacher after 1,200 updates. This checkpoint is distinct from the public student weights.

The shell recipes preserve the original run layout and GPU assignments. Use the checkout aliases in the runtime conventions when adapting the recipes to a fresh workspace. They depend on externally prepared references, object models, allocation lists, calibration files and checkpoints. The repository does not include those inputs, raw rollouts or generated viewer assets. The recipes alone cannot recreate the original training environment. See [runtime conventions](training/experiments/f1/README.md).

## Attribution

Built on [DexFly](https://ruoqu.cc/dexfly/) and its Dex-X Lab training code. Upstream source files in this distribution have been modified for these experiments. See the [MIT license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Obtain datasets, robot assets, weights and simulator software separately under their respective terms.
