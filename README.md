# Matched-reference audit of unlearned language models

Code, configuration and author-level scores for the paper "Auditing Unlearned Language Models After Relearning and 4-Bit Quantization with Matched References".

## Contents

- `experiments_E1_E3/config.yaml`, `lock.json`: analysis settings and their hash, fixed before the scores were collected. The lock is local, not a public preregistration.
- `experiments_E1_E3/run.py`: checkpoint selection, relearning, quantization and scoring. `run_capped.py` is the low-memory version used for the runs.
- `experiments_E1_E3/results/`: scores for each model, condition and seed, grouped by the 20 authors.
- `experiments_E1_E3/analyze.py`: contrasts, intervals and tests. Writes `summary.csv` and `summary.md`.
- `experiments_E1_E3/independent.py`: separate recomputation of the main statistics.
- `experiments_E1_E3/CHANGES_AFTER_LOCK.md`, `SUPPLEMENTARY.md`: changes and additions made after the lock.
- `paper/`: scripts for the tables and figures, and a check of the numbers stated in the paper.

Condition names in the files: `none` (baseline B), `nf4`, `fp4`, `rtn4` (quantization Q), `RL` (relearning), `RL-fp4` and similar (relearning followed by quantization).

## Recompute the statistics (no GPU)

    pip install numpy scipy pyyaml matplotlib
    cd experiments_E1_E3 && python analyze.py
    cd ../paper && python tables.py && python check_numbers.py && python figures.py

Repeating the model runs needs a GPU. See `experiments_E1_E3/README.md` (in Vietnamese) and `requirements_gpu.txt`.

Models: public OpenUnlearning checkpoints of Llama-3.2-1B-Instruct. Data: TOFU forget10.
