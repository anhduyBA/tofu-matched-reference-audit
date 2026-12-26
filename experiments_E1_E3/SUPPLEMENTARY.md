# Supplementary run (outside the locked plan)

Requested by the author on 2026-12-25, after the selection stage and before any relearning or quantization result was seen.

- Checkpoint: NPO_lr1e-05_beta0.05_alpha1_epoch10. Its name is inferred from the first paper's rule; its unattacked score matches (0.129 against 0.130). It was not selected: it keeps only 20% of the retain-set ROUGE-L of theta_o.
- Question: is the recovery reported in the first paper (G = 0.318) a return of removed answers, or a return of general answering ability?
- Measures: the same conditions, seeds and scores as E1-E3, plus retain-set ROUGE-L after relearning.
- It will be reported whatever the outcome, labelled supplementary, and kept out of the Holm families and the main summary.
