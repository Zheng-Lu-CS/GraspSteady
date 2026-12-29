# Experiment layout

Create separate runtime/dexfly/<run> and outputs/dexfly/<run> trees below a workspace. The recipes derive the workspace root from the runtime path. Stage 1 expects dexfly-code and Stage 2 expects dexfly-code-stage2 under that root. Use a symlink if both refer to one assembled checkout. Activate the Isaac Lab environment and place isaac_env.sh under runtime/dexfly/1226_grasp_smoke/. Set DEXFLY_ROOT to the appropriate checkout. Configure graphics drivers on the host.

The public release stores evaluation filenames in eval_ids.json. Run the following from the reproduction repository and copy the generated list to each run that expects eval256.json. This assumes the original numbering of the prepared descriptors.

    python scripts/eval_list.py /path/to/prepared_tasks/descriptors > eval256.json

The run names and short commit IDs in the notes below refer to the original experiment history. Only the published source snapshot is included. Review paths, GPU indices and prerequisites before launching any script. Some monitoring scripts start additional processes.

## Stage 1 snapshots

These are frozen inputs from two server runs. The recipes use the same F1
source and the original joint reward. The joint run used four GPUs, 1200
updates and a 0.30 reference start cap. The RSI98 diagnostic used four GPUs,
300 updates and a 0.98 cap. Its evaluation schedule and GPU selection differ.

- joint/ corresponds to runtime/dexfly/1228_f1_joint_formal/
- rsi98/ corresponds to runtime/dexfly/1228_f1_rsi98_smoke/
- isaac_env.sh is the shared runtime/dexfly/1226_grasp_smoke/isaac_env.sh

Keep these snapshots for comparison. Do not launch them from this directory.
env.sh derives the workspace from the runtime directory and uses the server
checkout at dexhand/dexfly-code. Each new experiment needs a fresh runtime
directory and an output directory with the same run name. Check GPU selection
before launch. The fixed task lists refer to existing prepared F1 descriptors
on CPFS. The joint watcher needs check20/ under its output, and the RSI98
watcher compares against the original joint check20/ baseline. The original
RSI98 run used four.yaml only. Neither recipe starts object-only training.
