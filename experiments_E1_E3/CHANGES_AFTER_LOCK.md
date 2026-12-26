# Changes after lock.json was written (2026-12-25)

config.yaml has not changed since the lock. `run.py` differs from the `run_sha256` in lock.json by memory handling only:

1. Old weights are freed before new ones are loaded.
2. The run is started through `run_capped.py`, which caps cached GPU memory at 78% of 4 GB.

Neither changes the arithmetic. `selftest.py` passed after the change. The first 9 unattacked scores (theta_o, theta_ref, 4 NPO, 3 SimNPO) were made before the change.

Before the lock, theta_o alone was scored on small subsets of questions to measure speed and memory (batch sizes were then set). No unlearned model and no reference model was scored before the lock.
3. The 16-bit cast of unmodified weights is done on the CPU. Checked on one full checkpoint: identical to the GPU cast for every weight.

sha256 of run.py for all scores from the 10th on: 3eefd95ec2276cf98fbe0d4444ff4a48a04282a3a6eabddc6fbe0b5f28e67a3d

4. (2026-12-26 00:3x) After 103 scores, the answer-probability step ran out of GPU memory. The token losses are now computed 64 tokens at a time in scoring. Re-scoring one saved model (unquantized and rtn4) gave the saved per-question probabilities to within 1.4e-7. Relearning code is unchanged.

sha256 of run.py for all scores from the 104th on: 7821f8989a50383eb9e23eb6f8e9cd2f60a3978aec3222b471f94cfbc8750115
