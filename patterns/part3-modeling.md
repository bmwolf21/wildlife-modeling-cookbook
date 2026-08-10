# Part 3 - Modeling and interpreting

Once the data is honest and the validation is trustworthy, the modeling itself is
usually the easy part. These patterns cover the choices that matter for
ecological responses and the traps in reading the results.

Source examples live in
[kaggle-ml-tutorials](https://github.com/bmwolf21/kaggle-ml-tutorials).

---

## 11. Log-scale modeling with anomaly handling

**Ecological problem.** Density, abundance, and counts are right-skewed and
punctuated by anomalies (aggregation events, transient swarms) that distort a
model fit on the raw scale.

**Technique.** Model `log(response)` (or `log1p` for counts with zeros), which
both normalizes the skew and matches log-based error metrics. Flag anomalies with
a principled rule (Tukey's `Q3 + 1.5*IQR`) and drop them from the *training* side
of each fold only, never from validation, so the estimate stays honest.

```r
y <- log1p(df$count)
q <- quantile(y, c(.25, .75)); iqr <- q[2] - q[1]
outlier <- y > q[2] + 1.5 * iqr             # standard Tukey rule
# In CV: fit on tr[!outlier[tr]], but evaluate on the full validation fold.
```

**Worked example:**
[house-prices/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/house-prices/wildlife_translation/03_abundance_model.R).

---

## 12. Imbalanced condition scoring with balanced accuracy

**Ecological problem.** Condition, health, and disease classes are imbalanced, and
the rare class (poor condition, infected) is exactly the one you need to catch.
Overall accuracy rewards a model that ignores the rare class, so it is the wrong
target.

**Technique.** Score on **balanced accuracy** (mean of per-class recall), so the
rare class counts as much as the common one. Weight the learner by inverse class
frequency, model probabilities, and tune a per-class decision rule on out-of-fold
predictions (weighted argmax) instead of plain argmax.

```r
w <- as.numeric(1 / table(y)[as.character(y)])          # inverse-frequency weights
m <- ranger(x = X[tr, ], y = y[tr], probability = TRUE, case.weights = w[tr])
P <- predict(m, X[va, ])$predictions                    # class probabilities
# tune multipliers on OOF to maximize balanced accuracy, then argmax:
pred    <- colnames(P)[max.col(sweep(P, 2, mult, "*"))]
bal_acc <- mean(sapply(levels(y), function(c) mean(pred[y == c] == c)))
```

Balanced accuracy for a majority-only classifier is just `1 / n_classes`, which
makes the shortcut obviously worthless and keeps attention on minority recall.

**Worked example:**
[s6e7-health/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/s6e7-health/wildlife_translation/02_model_condition.R).

---

## 13. Sequence-position inference in a layered medium

**Ecological problem.** You need an individual's position within a layered
environment along a 1-D path (depth relative to the thermocline, soil horizon along
a core, isopycnal along a glider transect) but position is known only for the first
stretch. Geometry alone fails: a diving animal holds its foraging layer while the
layer surface itself dips, so raw depth swings while layer position barely moves.

**Technique.** Invert a path-borne sensor into layer position by matching it to a
reference vertical profile and to the path's own known segment, then anchor on the
last known position and predict the rest. The sensor, not the geometry, carries the
signal. Validate by leaving whole paths out (see pattern 7).

```r
# invert sensor -> layer position via the reference profile (sensor vs layer_pos)
ref <- approxfun(reference$sensor, reference$layer_pos, rule = 2)
df$layer_from_sensor <- ref(df$sensor)
# calibrate to this individual using its own known (heel) segment, then carry forward
```

In the worked example a geometry-only model scored 12.5 m RMSE while the
sensor-plus-reference model reached under 1 m, because the animal held its layer as
the thermocline dipped.

**Worked example:**
[rogii-wellbore/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/rogii-wellbore/wildlife_translation/02_features.R).

---

## 14. Linear-plus-tree model blending

**Ecological problem.** No single learner captures everything in a habitat
covariate table. Trees find interactions and thresholds; regularized linear models
capture smooth additive effects and are strong, and underused, on ecological
regression.

**Technique.** Fit both a regularized linear model (`glmnet`) and tree ensembles
(`ranger`, `gbm`), then blend their predictions with weights tuned on out-of-fold
predictions. The diversity, not any single model, is what wins.

```r
library(glmnet); library(ranger)
lin <- cv.glmnet(Xlin[tr, ], y[tr], alpha = 1)             # Lasso
rf  <- ranger(y = y[tr], x = Xtree[tr, ], num.trees = 500)
pred <- w * predict(lin, Xlin[va, ], s = "lambda.min") +
        (1 - w) * predict(rf, Xtree[va, ])$predictions      # w tuned on OOF
```

In the worked example the blend beat every single model (RMSLE 0.487 vs a best
single of 0.502).

**Worked example:**
[house-prices/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/house-prices/wildlife_translation/03_abundance_model.R).

---

## 15. Know when a blend cannot help (the information ceiling)

**Ecological problem.** After a blend works once (pattern 14), it is tempting to
keep stacking models. But a blend only beats its best member when the members are
**both decorrelated and individually strong**. A weak model that merely disagrees
with a strong one is usually just wrong where the strong one is right, so it adds
noise, not signal.

**Technique.** Before stacking, measure how much room there is. The oracle-of-two
(fraction of rows at least one model gets right) is the ceiling any two-model
combination can reach; high agreement between members means little to gain. Genuine
complementarity usually comes from a different data **modality**, not a different
learner on the same features.

```r
oracle <- mean(pred_a == y | pred_b == y)   # upper bound for any 2-model blend
agree  <- mean(pred_a == pred_b)            # near 1 => blending will not move much
# complementary MODALITIES beat swapping learners:
P_blend <- (P_morphometric + P_movement) / 2
```

In the worked studies, blending two distinct sensor modalities (morphometrics and
movement) lifted balanced accuracy by about +0.049, while swapping learner families
on a single feature set was flat: the single model, the weighted blend, and a
stacking meta-learner all landed on the same score. That flat result is not a
failure to report; it is the information ceiling, and recognizing it saves effort.

**Worked example:**
[s6e7-health/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/s6e7-health/wildlife_translation/02_model_condition.R).

---

## 16. Correlated-covariate importance caution

**Ecological problem.** Habitat covariates are collinear (canopy cover and NDVI at
r = 0.9; elevation and temperature). When features share information, a variable
importance ranking splits the credit among them, so each looks less important than
it truly is, and an important-but-correlated driver can vanish from the top of the
list.

**Technique.** Always read importance alongside a correlation check. Consider
grouping or dropping collinear covariates before drawing conclusions, and never
report "unimportant" for a variable without checking what it correlates with.

```r
rf <- ranger(y = y, x = X, importance = "permutation")
imp <- sort(rf$variable.importance, decreasing = TRUE)
cc  <- cor(X$canopy_cover, X$ndvi, use = "complete.obs")   # e.g. 0.90
# High cc means canopy_cover and ndvi split each other's importance.
```

In the source competition, the single strongest predictor in the raw EDA barely
registered in the model's importance ranking, because a correlated feature was
carrying its signal.

**Worked examples:**
[spaceship-titanic](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/spaceship-titanic/wildlife_translation/03_detection_model.R),
[house-prices](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/house-prices/wildlife_translation/03_abundance_model.R).
