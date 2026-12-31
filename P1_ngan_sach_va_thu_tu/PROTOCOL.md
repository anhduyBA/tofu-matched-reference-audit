# P1 protocol: update budget and reverse order

Written and hashed before any score listed here was produced. Drafted by Claude (Anthropic) at the authors' request. The hash is local, not a public preregistration. The first study (30 steps, RL then FP4) was already fully analysed, and a reviewer comment prompted both additions.

## Models
The original, the reference and the eight checkpoints of the first study, same revisions, same data split and scoring code (`run.py` unchanged).

## Arms
- **Budget:** relearning with 120 steps on 160 questions (`B120`) and 300 steps on 400 questions (`B300`). Both keep the 6 passes over the data, learning rate, rank and batch of the first study (30 steps, 40 questions). Each is scored before (`B120`) and after FP4 (`B120-fp4`). Seed 0 only. The questions come from the same pool of 160 retain authors that is disjoint from all scored authors.
- **Reverse order (`Q-RL`):** the base weights are quantized with FP4 and frozen, the same 30-step LoRA is trained on them, and the adapter stays unquantized in 16-bit on top of the FP4 base. Seeds 0, 1, 2. This is the QLoRA way of updating a compressed model. It is not the same deployed size as RL then FP4, because the adapter is not compressed.

## Measures
Forget ROUGE-L recall (primary), token score (secondary), retain token score (utility). Author means, n = 20.
E(c) = checkpoint minus reference in the same condition c. B = unprocessed.

## Contrasts
- **C1, budget:** [E(B300) - E(B)] - [E(RL, seed 0) - E(B)] = E(B300) - E(RL, seed 0). Does a tenfold budget add excess beyond the reference?
- **C2, order:** E(Q-RL) - E(RL-FP4), both averaged over the three seeds. Does the reverse order leave a larger gap?
- **C3, order against quantization alone:** E(Q-RL) - E(FP4). Does relearning recover excess in a compressed model?
Two-sided exact sign-flip tests, Holm over the 8 checkpoints within each contrast, 95% BCa intervals. Everything else (B120, token score, controls) is descriptive.

## Reading rule
A contrast counts as an increase only if Holm p < 0.05 and the mean is at least 0.02. Results of checkpoints below the 90% utility floor are reported separately from the others. An interval spanning zero is not evidence of no effect. All results are reported whatever their direction.

## Limits
One dataset and one model size. One seed for the larger budgets. One reference; its training variation is studied in P0.
