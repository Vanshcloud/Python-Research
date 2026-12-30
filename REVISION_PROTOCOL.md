# Revision analyses: specification

Written 2026-12-30, **before any of these analyses was run**. All results of E1-E5 had been seen, and the analyses answer
reviewer comments, so all four are **post-hoc, exploratory and descriptive**. None enters the confirmatory family, none
changes a published number, and results are reported whatever they show. Frozen code (`src/`, `scripts/`, `configs/`,
fingerprint `48135b125ea0f279`) is not edited; new code is in `revision/`, new output in `results/revision/`.

## X1. Degree-matched negatives in link prediction (R2.3, R5.6)
- Same outer splits (`106b498b22f3`), seeds 0-9, test positives, embeddings, operators and classifier as the standard
  protocol. Tuned node2vec keeps the (p, q) it already selected (with uniform validation negatives); nothing is re-tuned.
- **Matching.** For each positive (u, v), draw u' and v' uniformly from the eligible nodes whose *residual-graph* degree is
  within a factor 1.1 of that of u and v. Residual degree is used because it is the degree the methods see. Accept if the
  pair is a non-edge of the full graph, not a self-pair and not already used. After 200 failed draws multiply the
  tolerance by 1.5 and continue; the final tolerance is recorded. Test and training negatives are disjoint.
- **Arms.** U: uniform negatives (must reproduce the published values). T: classifier trained as published, uniform
  negatives replaced by matched ones in the **test** set only. B: matched negatives in **both** sets. B is the headline
  arm, since its classifier is trained for the task it is tested on; T shows what the published classifier relied on.
- **Match check.** Preferential attachment should fall to about 0.5 by construction. That is a check, not a finding.
- **Report.** Mean and SD of ROC-AUC over 10 seeds, and which method/operator is highest.

## X2. GCN training traces on BlogCatalog (R5.5)
- The 3 collapsed E1 splits (10%/s9, 30%/s3, 50%/s6) and the other nine 50% splits. For each weight decay, repeat the
  selection fit with the same seed for all 1000 epochs, recording validation Macro-F1 per epoch.
- The published stopping rule is applied to the trace afterwards: it must return the published selected epoch.
- **Report.** Selected epoch, epoch at which training stopped, and whether validation Macro-F1 later leaves the plateau.
  Validation data only; no test score is computed.

## X3. Validation-chosen thresholds in classification (R5.4, R4.2)
- E1 at 50% labels, eligible nodes, seeds 0-9, both datasets; the six primary methods and their published configurations.
- Classifier fitted on the inner training part, scored on the validation part, thresholds chosen there, classifier refitted
  on the full training set, thresholds applied once to the test nodes.
- **Rules.** G: one global probability threshold with the best validation Macro-F1. L: one threshold per label with the best
  validation F1 for that label; a label without validation positives uses the global one. Candidates: the observed
  validation scores. Ties: the highest threshold.
- The label-count rule and the 0.5 threshold are recomputed and must reproduce the published values.
- **Report.** Macro-F1 mean and SD per rule, and whether the order of methods changes.

## X4. Rejection-sampler cost for biased walks (R5.7, R4.4)
- Mean number of proposals per accepted step for each (p, q) in the 5x5 grid, on BlogCatalog, PPI and the E5 graph with
  n = 10^5 (graph seed 1000), with the published walk settings and seed 0. This is a count, independent of hardware.
- The share of walk generation in the E5 embedding time is computed from the existing raw timings.
- No new timing run is made.
