# Reward B
Copy the archived rsi98 runtime files into a fresh runtime directory, replace
four.yaml and evaluate.py with these versions, and omit compare.py (it refers
to an older control). Use bash launch.sh 4 with the CPFS paths documented in
the parent README. Train from scratch for 300 updates. The only training
configuration difference is object_reward_mode. Evaluation uses the same
tasks, policy inference, and hold criterion as RSI98, plus extra diagnostics.
After launch.sh starts the watcher, run bash compare_b.sh from the same runtime directory. It replays all six archived RSI98 checkpoints to collect the new metrics and writes pairs.json.
