# Transport evaluation

All three teachers used nominal asset centers of mass. B and C each used four GPUs, 1,024 environments per GPU and 32 control steps per PPO update. The training mix was 80% regular and 20% high intensity. C applied a mean Huber loss on actual joint-angle second differences scaled by one degree, with weight 0.0031699. Histories reset independently per environment and exclude the first two control steps.

Each condition used 256 training configurations, five evaluation motions and two randomization seeds. The trials measure robustness to the evaluation motions on known configurations. They do not measure generalization to unseen objects.

- **Lift** requires at least three frames with contact above 0.01 N and clearance of at least 30 mm during frames 81–116.
- **Valid hold** requires clearance of at least 30 mm throughout the last 30 frames, contact on at least 27 of them and no measured penetration above 5 mm from frame 57 onward. Penetration is sampled at the end of each control step. This threshold is a simulation diagnostic.
- **Retention** divides the count meeting both criteria by the lift count. Lift and valid hold each use all 2,560 trials.
- **Oscillation** uses measured 30 Hz joint angles. After centering and Hann windowing frames 127–236, compute 5–15 Hz RMS per joint and average over the five thumb joints or 17 other joints. Final paired comparisons exclude trials with any early reset, leaving 2,554 high and 2,555 regular trials.

| File | Contents |
|---|---|
| [grasp_metrics.csv](grasp_metrics.csv) | Counts, retention fraction, penetration, clipping and missed contact |
| [compare.csv](compare.csv) | Model minus baseline in percentage points, gains and losses |
| [loss_stage.csv](loss_stage.csv) | B to C changes by failure stage |
| [jitter_metrics.csv](jitter_metrics.csv) | Phase-specific RMS and second differences in degrees |
| [hf_compare.csv](hf_compare.csv) | Paired RMS differences in degrees and relative changes in percent |
| [joint_tail.csv](joint_tail.csv) | Per-joint distributions and worst joint per group |
| [delay_metrics.csv](delay_metrics.csv) | Oscillation by command delay in frames |
| [learning_check.csv](learning_check.csv) | Training statistics averaged across four workers |

High and low denote high-intensity and regular motion. Init denotes the Stage 1 teacher with the corrected controller before Stage 2 training. Intervals use 10,000 paired bootstrap draws over configuration IDs, keeping both seeds and all motions together. They exclude training-seed uncertainty.
