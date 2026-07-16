# Part 1 - Preparing messy survey data

Survey data is never clean. The patterns here turn the mess into honest features
without inventing information that was not collected.

Source examples live in
[kaggle-ml-tutorials](https://github.com/bmwolf21/kaggle-ml-tutorials).

---

## 1. Structural vs genuine missingness

**Ecological problem.** A blank covariate can mean two very different things: the
feature is genuinely *absent* at the site (no water body, so no water depth), or
it was simply *not recorded*. Treating an absence as an unknown, and imputing a
plausible value, invents habitat that is not there.

**Technique.** Split missingness by cause. For "absent-feature" columns, fill the
categorical with an explicit `"None"` and its paired size/amount with `0`.
Reserve real statistical imputation for genuinely unmeasured covariates.

```r
# Absent-feature columns: NA means the feature does not exist.
none_cat  <- c("riparian_quality", "canopy_quality")   # -> "None"
zero_num  <- c("riparian_width_m", "canopy_height_m")   # -> 0
for (c in none_cat) df[[c]][is.na(df[[c]])] <- "None"
for (c in zero_num) df[[c]][is.na(df[[c]])] <- 0
# Only genuinely-unmeasured columns (e.g. soil_moisture) get real imputation.
```

**Worked example:**
[house-prices/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/house-prices/wildlife_translation/02_features.R).

---

## 2. Neighbor-based covariate imputation

**Ecological problem.** A covariate that is constant within a sampling unit
(land cover within a transect, or a value that varies smoothly in space) goes
missing at some sites. A global mean is a poor guess.

**Technique.** Fill from the site's neighbors: the mode or median within its
transect, region, or nearest sites. This is more accurate and structurally
justified, using only feature information (never the response), so it does not
leak.

```r
# Fill a missing covariate with the median of its region.
df$soil_moisture <- ave(df$soil_moisture, df$region, FUN = function(v) {
  v[is.na(v)] <- median(v, na.rm = TRUE); v
})
# Categorical version: fill with the most common value among group-mates.
```

**Worked examples:**
[spaceship-titanic](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/spaceship-titanic/wildlife_translation/02_features.R)
(mode within transect),
[house-prices](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/house-prices/wildlife_translation/02_features.R)
(median within region).

---

## 3. Effort-corrected (deterministic) imputation

**Ecological problem.** Detection depends on effort. A site with zero survey
effort is a *structural* zero (nothing could be detected), not a true absence,
and its missing values are logically determined, not random.

**Technique.** Encode the logical constraints before any model-based imputation:
any detection implies effort > 0; a passive or zero-effort site implies zero
counts across methods. This separates structural from statistical missingness.

```r
# Any active detection => the site was surveyed.
df$passive_site[rowSums(df[, method_cols], na.rm = TRUE) > 0] <- FALSE
# A passive site records zero effort on every active method.
passive <- which(df$passive_site)
for (m in method_cols) df[[m]][passive][is.na(df[[m]][passive])] <- 0
```

**Worked example:**
[spaceship-titanic/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/spaceship-titanic/wildlife_translation/02_features.R).

---

## 4. Hierarchical sampling-ID decoding

**Ecological problem.** The sampling design (transect -> site -> visit) is often
buried inside compound identifiers instead of being available to the model as
covariates.

**Technique.** Decode the IDs into explicit features: transect size, whether a
site is isolated, position within the unit. This hands the model the sampling
hierarchy that drives shared fate among nearby samples.

```r
library(dplyr)
df <- df %>% group_by(transect_id) %>%
  mutate(transect_size = n(),
         is_isolated = as.integer(transect_size == 1)) %>%
  ungroup()
```

**Worked example:**
[spaceship-titanic/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/spaceship-titanic/wildlife_translation/02_features.R).

---

## 5. Ordinal habitat-quality encoding

**Ecological problem.** Ordered ratings (forage quality Poor < Fair < Good <
Excellent; a disturbance severity scale) carry order that one-hot encoding throws
away, leaving the model to relearn it from scratch.

**Technique.** Map ordered categories to ordered integers so the ranking is
explicit. Reserve one-hot encoding for truly nominal categories.

```r
QMAP <- c(None = 0, Poor = 1, Fair = 2, Good = 3, Excellent = 4)
for (c in c("forage_quality", "cover_quality"))
  df[[c]] <- unname(QMAP[ifelse(is.na(df[[c]]), "None", df[[c]])])
```

**Worked example:**
[house-prices/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/house-prices/wildlife_translation/02_features.R).
