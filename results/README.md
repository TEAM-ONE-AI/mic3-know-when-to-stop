# Final experiment results

| Directory | Contents |
|---|---|
| `official/` | Official measurement and policy scores, per-ROI results |
| `matched_policy/` | Earlier matched acquisition comparison |
| `direct_benefit/` | Held-state direct gain and risk models, diagnostics, traces |
| `continuous_gain/` | Continuous marginal gain and one-view allocation |
| `cost_matched_audit/` | Strict within-ROI random allocation control and actual cases |
| `acquisition_decisions/` | Headline scores, 133-case confusion matrices and signed gains |
| `reliability/` | Spatial disagreement and perturbation comparisons |
| `training_support/` | Training-source support diagnostics and models |
| `stopping/` | Decoupled acquisition/risk comparison |

[overview.png](overview.png) displays the headline results; [acquisition_examples.png](acquisition_examples.png) shows an actual helpful and harmful upgrade. [reliability_stopping.png](reliability_stopping.png) summarizes the separate stopping analysis.

Archived scientific results are preserved byte-for-byte, with descriptive directory names. `python scripts/verify_results.py` reconstructs the headline decision audit; `python scripts/reproduce.py all` repeats the seven cached stages. Raw images and the pretrained DINO encoder are not included.
