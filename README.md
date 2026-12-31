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
- `P0_mo_rong/` (first extension, Sects. 3.4, 4.5 and 4.6): 11 references, 11 originals and 24 screened checkpoints. `PROTOCOL.md`, `config.yaml` and `lock.json` were fixed before the new models were scored. `controls.py` runs the models, `analyze_controls.py` applies the decision rule, `responses.py` computes content recall, `screening.json` lists the screening results.
- `P1_ngan_sach_va_thu_tu/` (second extension, Sects. 3.4 and 4.7): larger update budgets and the reverse order. Same layout, with `extra.py` and `analyze_extra.py`.
- `paper/extensions_check.py`: separate recomputation of the control-panel and qualified-checkpoint numbers. It also gives the token-score results of Sect. 4.6, which were not part of the protocol. `paper/figure3.py` draws Fig. 3.

Extra condition names: `B120`, `B300` (120 and 300 relearning steps), `Q-RL` (quantization, then relearning).

Condition names in the files: `none` (baseline B), `nf4`, `fp4`, `rtn4` (quantization Q), `RL` (relearning), `RL-fp4` and similar (relearning followed by quantization).

## Recompute the statistics (no GPU)

    pip install numpy scipy pyyaml matplotlib
    cd experiments_E1_E3 && python analyze.py
    cd ../paper && python tables.py && python check_numbers.py && python figures.py

For the two extensions (these scripts import `run.py`, so install `requirements_gpu.txt` first; no GPU is used):

    cd P0_mo_rong && python analyze_controls.py
    cd ../P1_ngan_sach_va_thu_tu && python analyze_extra.py
    cd ../paper && python extensions_check.py && python figure3.py

Repeating the model runs needs a GPU. See `experiments_E1_E3/README.md` (in Vietnamese) and `requirements_gpu.txt`.

Models: public OpenUnlearning checkpoints of Llama-3.2-1B-Instruct. Data: TOFU forget10.
