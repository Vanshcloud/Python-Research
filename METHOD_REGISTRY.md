# Method Registry (frozen with EXPERIMENT_PROTOCOL_FROZEN.md)

This registry keeps four categories apart: **methods** (compared learners), **hyperparameter
searches** (procedures that configure a method, never compared as methods), **sensitivity arms**
(alternative settings, always reported separately from primary results), and **diagnostics**
(reported as diagnostics rather than primary results). Method IDs are the `method` column of the raw result files.

## Primary methods (node classification)

| ID | Name | Definition | Tuned? | Used in | Raw `method` |
|---|---|---|---|---|---|
| **M1** | DeepWalk | First-order uniform random walks (separate walker) + Skip-gram with **hierarchical softmax**. d=128, r=10, l=80, k=10, 1 epoch, sub-sampling 1e-3. The original DeepWalk of Perozzi et al.; **not** [4]'s DeepWalk configuration (see M2). | no | E1, E3, E4, E5 | `deepwalk` |
| **M2** | node2vec (p = q = 1) | node2vec's second-order walker with p = q = 1 + Skip-gram with negative sampling (5). Same code path as M3. A control, not called DeepWalk. **Verified: this is the configuration of [4]'s "DeepWalk" baseline**, which [4] §4.2 switched to negative sampling, so M2 is the like-for-like arm for [4]'s DeepWalk numbers. | no | E1, E3, E4 | `node2vec_p1_q1` |
| **M3** | node2vec (tuned) | As M2, with (p, q) from H1 chosen on validation data only; variants below | via H1 | E1–E5 | see below |
| **M4** | LINE | First + second order (d/2 each), per-order L2 normalisation, concatenated; reference update rule; 10⁸ samples per order, **a reproduction implementation decision selected by validation-only convergence analysis (H3)**, not [4]'s configuration | budget only (H3, done) | E1, E3, E4 | `line` |
| **M5** | **Spectral-Normalised** | Top-d (smooth-end) eigenvectors of D^-1/2 A D^-1/2 with Ng–Jordan–Weiss row normalisation. An **improved baseline**, never presented as the reproduction of [4]. | no | E1, E3, E4 | `spectral` |
| **M6** | GCN (identity features), *extension* | 2-layer GCN, X = I (transductive, featureless); weight decay and epochs via H2 | via H2 | E1, E3 | `gcn_identity`, `gcn_identity_locked` |

### M3 variants (how the tuned configuration is obtained)

| Variant | Experiment | Selection | Raw `method` |
|---|---|---|---|
| M3-sel | E1 | Per (dataset, node set, train fraction, seed): the grid member with the best **validation** Macro-F1 (inner 75% / validation 25% of that training set); its test score, identical to retraining on the full training set, is evaluated once | `node2vec_selected` (written by `scripts/select_node2vec.py`) |
| M3-lock | E2, E3 | One (p, q) per dataset: highest **mean validation** Macro-F1 over the 10 seeds at the reference setup (clean graph, d = 128, 50% labels, eligible nodes, top-k); ties go to the first in grid order. Derived by `scripts/lock_reference.py` from E1, then fixed. | `node2vec_locked[_d…]` |
| M3-lp | E4 | Per (dataset, seed, protocol): best **validation-edge** AUC (Hadamard) on the inner split, with embeddings re-learned on the inner residual graph | `node2vec_selected` (link prediction) |
| M3 (E5) | E5 | Timing only: the second-order walker with p = q = 1 (running time does not depend on labels) | `node2vec` (scalability) |

## Link-prediction heuristics (E4 only, no training)

| ID | Name | Score on the residual graph |
|---|---|---|
| L1 | Common Neighbors | \|N(u) ∩ N(v)\| |
| L2 | Jaccard's Coefficient | \|N(u) ∩ N(v)\| / \|N(u) ∪ N(v)\| |
| L3 | Adamic–Adar | Σ_{w ∈ N(u)∩N(v)} 1 / log \|N(w)\| |
| L4 | Preferential Attachment | \|N(u)\| · \|N(v)\| |

## Hyperparameter searches (not methods)

| ID | Configures | Search space | Selection data | Output |
|---|---|---|---|---|
| H1 | M3 | (p, q) ∈ {0.25, 0.5, 1, 2, 4}² (25 candidates; `node2vec_p{p}_q{q}` in raw files) | validation nodes (E1) / validation edges (E4) | M3-sel, M3-lock, M3-lp |
| H2 | M6 | weight decay ∈ {0, 5e-5, 5e-4}; epochs by early stopping (no stop before 100, patience 50, max 1000); hidden 128 fixed | validation nodes | selected config retrained on all training nodes; locked mode for E3 |
| H3 | M4 | samples per order ∈ {10⁶, 3·10⁶, 10⁷, 3·10⁷, 10⁸, 3·10⁸} | validation nodes only (`pilot_line_budget`, 3 seeds, 50% labels) | locked budget per dataset (`results/aggregated/pilot_line_budget_locked_budget.csv`) |

## Sensitivity arms (reported separately, never mixed with primary results)

| ID | Arm | Varies | Experiment |
|---|---|---|---|
| S1 | **Spectral-Original** | same eigenvectors, no row normalisation or feature scaling. The configuration closest to [4]'s protocol and results; the fidelity arm for [4]'s Spectral (PROTOCOL_FIDELITY_REPORT.md §5.1). | E1 (`spectral_unnormalized`) |
| S2 | GCN, degree-bin features | X = one-hot ⌊log₂ deg⌋ (the old manuscript's feature idea) | E1 only (excluded from robustness by decision) |
| S3 | PPI all-nodes evaluation | the 30 isolated proteins included with zero vectors | E1 (`node_set = all`) |
| S4 | 0.5-threshold decision rule | multi-label decision rule | all classification (`decision_rule = threshold_0.5`) |
| S5 | Strict held-edge link-prediction protocol | classifier trained and tested on disjoint halves of the held-out pool | E4 (`protocol = strict`) |
| S6 | p–q test surface | test scores of all 25 H1 candidates (descriptive; never used for selection) | E1 |
| S7 | **LINE-Original** | LINE at [4] §4.2's equal-sample rule read literally: K = r·l·\|V\| samples for k = 10 epochs, split over the two orders (4.1248·10⁷ per order on BlogCatalog, 1.556·10⁷ on PPI). The fidelity arm for [4]'s LINE. | E1 (`line_original`) |

## Sensitivity and robustness experiments (defined in the frozen protocol)

- **E2** varies d ∈ {16, 32, 64, 128, 256} for M3-lock.
- **E3** varies graph corruption for M1, M2, M3-lock, M4, M5 and M6 (locked).
- **E5** varies graph size for M1 and M3 (timing).

## Diagnostics and validation-only pilots (use clarified 2026-10-03)

`smoke*`, `sanity` and `probe_*` are historical implementation diagnostics, not final experimental results.
`pilot_spectral` and `pilot_line_budget` each use three seeds and validation data only. The LINE pilot
supplies the H3 budget lock; its validation scores are also cited to document the budget discrepancy.
The Spectral pilot supplies configuration diagnostics cited in the spectrum-end/scaling discussion.
Neither pilot is a powered primary comparison. The earlier wording "never cited" and "only product is
the H3 lock" did not describe their actual manuscript use.
