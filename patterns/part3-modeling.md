# Part 3 - Modeling and interpreting

Once the data is honest and the validation is trustworthy, the modeling itself is
usually the easy part. These patterns cover the choices that matter for
ecological responses and the traps in reading the results.

Source examples live in
[kaggle-ml-tutorials](https://github.com/bmwolf21/kaggle-ml-tutorials).

---

## 10. Log-scale modeling with anomaly handling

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

## 11. Linear-plus-tree model blending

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

## 12. Correlated-covariate importance caution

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
