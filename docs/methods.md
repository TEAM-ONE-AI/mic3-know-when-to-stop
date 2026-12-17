# Scientific method and evaluation

## Methods

**Measurement.** The statistical model uses 17 multiscale rank-normalized intensity and texture features and a logistic classifier. The second model uses frozen DINOv2 ViT-S/14 features and a lightweight supervised head. For the extended study, the estimated fractions from the two architectures and the available views are averaged, rather than fusing predicted masks.

**Training and validation.** The three specimen states are held out in turn. Inner single-state fits produce training features for decision regressions, and the outer held-state prediction is scored against the reference annotation. Region-balanced weights sum to one per physical ROI. No held-out reference label or unobserved image is used in the decision features.

**Acquisition.** The frame-level model predicts continuous marginal reduction in absolute fraction error from nine observed-only features. The ridge penalty is 4 with training-only scaling. For each optional view, subtract λ times its relative additional cost from predicted improvement; acquire the highest positive-net-gain view or keep the initial estimate. The headline operating point uses λ=1 and full acceptance, isolating acquisition from abstention.

**Matched controls.** Random allocation permutes decisions within strata with identical specimen, ROI, official flag and four-view cost vector. The strict control preserves ROI-balanced and pooled costs and coverage. Results are means of 100 conditional allocation permutations, not independent specimen trials.

**Metrics.** Absolute fraction errors are expressed in percentage points (pp). The main MAE averages within each physical ROI and then across the 12 ROIs. The acquisition matrix instead reports unweighted case counts. Signed gain is initial absolute error minus counterfactual two-view absolute error. Cost uses dwell × pixel count, normalized to the initial acquisition.

**Reliability.** Spatial model disagreement, actual image perturbations and distance from training-source feature support are evaluated separately. The resulting failure scores are not calibrated probabilities. Accepting only cases with a low predicted risk can lower accepted error by also rejecting measurements, so acceptance coverage and matched controls must be reported.

## Limitations

- The 133 image groups represent 12 physical ROIs across three specimen states, not 133 independent specimens.
- The acquisition comparison is recorded-image replay, not live microscopy. Relative cost is a proxy, not measured microscope wall time.
- The repeated exploratory comparisons do not constitute independent external validation. A calibrated guarantee of absolute area-fraction error within 5 pp has not been demonstrated.
- The full extended raw-image feature extraction and DINO head refitting require original inputs and model weights not in the repository. Bundled derived caches permit decision-study reproduction only; the official statistical experiment has a separate raw-data route.
