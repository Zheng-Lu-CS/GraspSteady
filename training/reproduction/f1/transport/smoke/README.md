# Stage 2 diagnostic experiment

Artifact root outputs/dexfly/1229_s2_transport_smoke, runtime scripts in runtime/dexfly/1229_s2_transport_smoke. Scripts resolve the workspace from their runtime directory. Source env.sh there. The 200-update experiment is complete. No production run or Student launch.

The 155 fixed scenes use the manifest from 1229_stage2_transport_smoke. train4096.json uses 2954 unique pool descriptors, grouped by model and distributed as 739/739/738/738. Geometry was first built with 12-frame initial velocity taper, 26 failures repaired with 18, three required 32, and 981/2574 had their initial angular carry-over adjusted. The final geometry.jsonl row for each id is authoritative. Code revisions are recorded in revision. The source data remain unchanged.

Final PPO lineage (exclude discarded updates 21–30 in cont):
- part/update_10.pt from Stage 1 B1200
- cont/update_20.pt resumed from part, with independent environment resets
- recover/update_150.pt resumed from cont/update_20.pt after a joint contact-count / finite-state guard, contact buffer increased from 64 to 192. Gate at 150 halted this process after 3 unsuccessful lift checks.
- recoverTail/update_200.pt resumed only to complete the diagnostic, reviewed in review150.json. Gate 150 remains failed.

Analysis in the run directory, after sourcing env.sh:
    python signals.py part cont recover recoverTail
    python summarize.py
    python paired.py
    python closeout.py
    python deep.py
    python mechanism.py

The original and diagnostic sets are raw and high. The paired 256 x 5 sets are low and hard with future motion masked. Main comparisons use the first baseline and 200 runs. Joint acceleration proxy in by_motion.csv uses baseline repeat 0r because the first baseline did not record joint samples. Fixed high masks and control interventions are separate tests. The 5 mm clearance screen uses the terminal substep of each 30 Hz control interval only. Independent contact controls use the unmasked policy at identical initial states. The 10k bootstrap resamples whole configurations, not independent motions or independent training seeds.
