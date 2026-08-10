# Wildlife Modeling Cookbook

A practical, pattern-oriented guide to applied machine learning for
wildlife and environmental data, in R.

Each entry distills one reusable technique: the ecological problem it solves, how
to do it, a short illustrative snippet, and a link to a full worked example. The
patterns were developed by taking public Kaggle machine-learning competitions,
solving them honestly, and then translating the techniques to a wildlife use case.
This cookbook is the ecology-facing distillation; the competition write-ups live
separately in
[kaggle-ml-tutorials](https://github.com/bmwolf21/kaggle-ml-tutorials).

The organizing idea: the hard parts of modeling survey data are rarely the
algorithm. They are getting the data honest (messy missingness, sampling
structure), validating in a way that will not lie to you (autocorrelation in space,
time, and individual identity), and interpreting results without fooling yourself.
The patterns are grouped accordingly.

## Contents

### Part 1 - Preparing messy survey data
[patterns/part1-data-prep.md](patterns/part1-data-prep.md)
1. Structural vs genuine missingness
2. Neighbor-based covariate imputation
3. Effort-corrected (deterministic) imputation
4. Hierarchical sampling-ID decoding
5. Ordinal habitat-quality encoding

### Part 2 - Validating honestly
[patterns/part2-validation.md](patterns/part2-validation.md)
6. Spatial-block cross-validation
7. Leave-whole-individuals-out (group) cross-validation
8. Out-of-time evaluation for forecasts
9. Horizon-safe lag and rolling features
10. Extrapolation-safe temporal features

### Part 3 - Modeling and interpreting
[patterns/part3-modeling.md](patterns/part3-modeling.md)
11. Log-scale modeling with anomaly handling
12. Imbalanced condition scoring with balanced accuracy
13. Sequence-position inference in a layered medium
14. Linear-plus-tree model blending
15. Know when a blend cannot help (the information ceiling)
16. Correlated-covariate importance caution

## How to read this

Each pattern is self-contained. If you have a specific problem (a covariate is
missing at some sites; your cross-validation looks too good; you need to forecast
counts), jump to the relevant pattern. The snippets are illustrative R, meant to
convey the idea, not to be a drop-in library.

## Source and reproducibility

Every pattern links to a full, reproducible worked example in
[kaggle-ml-tutorials](https://github.com/bmwolf21/kaggle-ml-tutorials), where the
same technique is applied to a simulated survey dataset. The examples use base R
plus `dplyr`, `ranger`, `glmnet`, `gbm`, and `ggplot2`.

## License

MIT. See [LICENSE](LICENSE).
