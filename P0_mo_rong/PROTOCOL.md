# P0 protocol: control panel, qualified checkpoints and a decision rule

Written and hashed (`lock.json`) before any model listed under `references`, `originals` or `screen` in `config.yaml` was scored by us.
Drafted by Claude (Anthropic) at the authors' request. The lock is local; it is not a public preregistration.

## What was already known
The first study (10 main models, 64,000 saved responses) was fully analysed. Content recall was chosen after seeing those responses. It therefore needs the test below on models not used to choose it.

## Models
- **References (11):** the first study's reference and the 10 public `neg_..._retain90` models. By their names they were trained on retain90 only, with 5 learning rates and 2 epoch counts.
- **Originals (11):** the first study's original model and the 10 public `pos_..._full` models: trained on all authors, same grid.
- **Candidates (24):** 8 unlearning methods, 3 learning rates each. Fixed rule: 10 epochs, middle beta where there is one, largest retain weight; RMU layer 10, coefficient 10; SimNPO beta 3.5, delta 1, gamma 0.125. Chosen from the names only.

The references differ in learning rate and epochs. Their spread is **training-recipe variation, not pure seed variation**. No seed claim may be made from them.

## Conditions
Unprocessed, FP4, relearning (RL, seed 0), RL then FP4. Code and settings are those of the first study (`run.py` unchanged).

## Measures
- **Content recall (candidate primary):** share of the answer's content words, not present in the question and not function words, that occur in the response. Averaged per author.
- **ROUGE-L recall:** as in the first study.
- **Position:** (model - mean reference) / (mean original - mean reference) in the same condition. 0 = like a reference, 1 = like an original. Reported only beside the verdict.

## Eligibility
A control counts if its retain ROUGE-L is at least 90% of the original model's.

## Decision rule, per condition and measure
1. Limit = one-sided 95% prediction limit for one new reference, from the eligible references (t distribution).
2. A condition is **resolvable** if at least 80% of eligible originals exceed the limit and at most 1 reference exceeds the limit computed from the others.
3. Verdict for a model: not resolvable -> *inconclusive*; score above the limit -> *above references*; otherwise -> *within references*. "Within references" is not proof of deletion.

## Validation criteria
- V1: at most 1 false alarm among eligible references, leaving each one out in turn.
- V2: at least 80% of eligible originals detected.
- V3: content recall is adopted only if, in every condition, it detects at least as many originals as ROUGE-L and passes V1. Otherwise ROUGE-L stays primary.
- V4 (comparison): false alarms of the usual practice, i.e. one reference and an author-level bootstrap interval above zero.

## Qualified checkpoint
On the 10 selection authors (even positions): content recall and ROUGE-L both no higher than the highest eligible reference, and retain ROUGE-L on the even retain authors at least 90% of the original model's. Every qualified candidate, with no cap, goes through all conditions. Its outcomes are read on the 10 other authors only. If none qualifies, that is the result; the rule is not relaxed.

## Consequence for the first paper
If the RL->FP4 limit minus the mean reference exceeds 0.065 on ROUGE-L, the statement that seven checkpoints stayed above the reference after both steps must be restated as within recipe variation for those below the limit.

## Limits
One dataset, one model size, one publisher, one relearning seed for the new models, automatic word measures, no human rating.
