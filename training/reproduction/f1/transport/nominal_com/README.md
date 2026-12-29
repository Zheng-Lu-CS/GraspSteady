# Stage 2 nominal COM, paired smoke only

Overlay these files on ../smoke in a fresh runtime run directory with matching output directory. Copy the train4096.json and cal0/params.npz (actuator limits) from 1229_s2_transport_smoke into that output directory. The fixed pools are read-only. Run launch_still.sh then static_check.py under env.sh, baselines.sh then verify_baseline.py. Inspect results and free GPUs before run_checks.sh. Do not reuse output directories.

Each object starts from the same physical asset. Keep the startup COM event to preserve random draws and set its offset range to zero. The only training change from the previous 200-update smoke is nominal_object_com. Explicit segments end at 10, 20, 150, 200 with the same process seeds as the previous retained updates. Training cards 4–7, original and 155 fixed checks 0–1, DR checks 2–3. An evaluation pause requires review. Fixed rollouts record the actual palm, joint and object poses at 30 Hz.

Controls and reports

- ready.sh waits for all baseline jobs and checks that all eight devices are free before run_checks.sh. Optional plain.sh uses idle GPUs between evaluations and after training.
- Under env.sh, run signals.py part cont recover recoverTail, finalize_control.py, compare.py, signal_compare.py, plainstats.py, risk.py and pack.py after the last evaluation. The old and new metrics use identical sample definitions. Signal comparisons select full observed windows with starting reference at or before F56, excluding the first episode per slot to avoid truncated observation windows.
- Extract data.js.gz alongside viewer/index.html and app.js. Use the local b1200 report's existing three.js, robot.js, kinematics.js and LICENSE. No connection required during playback.
