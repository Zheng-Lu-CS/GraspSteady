# Stage 2 frozen-policy transport audit

Baseline 7efdd09. No PPO calls. The entry adapter replaces the learning call with a frozen inference harness and requires the expected launcher source. Fixed runs do not use control DR. The 155 rows are specific to this audit and use one 267-frame clip per environment. Keep the original workspace with its F1 assets, 1226_grasp_smoke environment script and Reward B update 1200. The training tree for this audit is dexfly-code-stage2.

From a fresh runtime/dexfly/<run> directory, copy this folder's top-level scripts, settings and YAML files and the selected.json file from runtime/dexfly/1229_stage2_transport_smoke. Choose an available GPU. Commands in order:

    source env.sh
    mkdir "$Y"
    python generate.py
    python support.py
    bash run.sh 1
    CFG=guarded.yaml bash run.sh 2
    CFG=online.yaml CHECK_ONLINE=1 bash run.sh online3
    python audit.py
    python verify.py
    python ranking.py
    python export.py 1
    python curves.py

Each replay is scored on its own states by both formulas. The raw and guarded task terms are checked against Isaac Lab before time scaling. Do not infer treatment effects from differences between two repeats. PD bypasses the learned action path, so use teacher-only scores for return comparisons. Contact depth is sampled on the final substep. The 5 mm diagnostic is not a validated physical cutoff. Online sampling uses CPU per reset and has not been profiled for training.

Offline viewer: copy web contents to a report directory with three.js, robot.js, objects.js and kinematics.js from the original transport31 report. Put metrics.csv and rewards.csv there. Put frames.gz, curves.gz, reward.gz and stats.json inside tools. Run (cd tools && node build.cjs) followed by node tools/check.cjs on macOS with Chrome. The webpage contains replay 1, while rewards.csv contains both repeats.
