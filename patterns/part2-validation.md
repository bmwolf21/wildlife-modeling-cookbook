# Part 2 - Validating honestly

The fastest way to fool yourself in ecological modeling is a cross-validation
scheme that lets the model peek at neighbors in space, time, or identity. These
patterns give you performance estimates that will hold up in the field.

Source examples live in
[kaggle-ml-tutorials](https://github.com/bmwolf21/kaggle-ml-tutorials).

---

## 6. Spatial-block cross-validation

**Ecological problem.** Nearby sites resemble each other (spatial
autocorrelation). A random train/test split puts a site in the test fold right
next to its near-twin in the training fold, so the model interpolates and the
score looks far better than it will in a new area.

**Technique.** Assign whole spatial blocks (grid cells or regions) to folds, so
training and test areas never touch. Report the block-CV score; compare it to
random CV to see the optimism you would otherwise have believed.

```r
# Tile coordinates into a grid, assign whole blocks to folds.
bx <- cut(coords$x, breaks = seq(0, 100, length.out = 6), include.lowest = TRUE)
by <- cut(coords$y, breaks = seq(0, 100, length.out = 6), include.lowest = TRUE)
block <- factor(paste(bx, by))
fold  <- setNames(sample(rep(1:5, length.out = nlevels(block))), levels(block))
spatial_fold <- fold[as.character(block)]   # leave-whole-blocks-out CV
```

In the worked example, random CV reported accuracy 0.74 while spatial-block CV
reported 0.67: the 0.07 difference was pure optimism from ignoring space.

**Worked example:**
[spaceship-titanic/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/spaceship-titanic/wildlife_translation/03_detection_model.R).

---

## 7. Leave-whole-individuals-out (group) cross-validation

**Ecological problem.** The same individual is often measured more than once
(repeat captures, relocations, multiple tag records), and each individual carries a
persistent bias: its own tag calibration, its own held foraging layer, its own body
plan. A random split scatters one animal's records across train and test, so the
model memorizes that animal's bias and the score looks far better than it will on
new animals. Same trap for repeated visits to a site or repeated passes along a
path.

**Technique.** Assign whole individuals (and, where they cluster, whole sites) to
folds, so no individual appears in both train and test. This is the identity
analogue of spatial-block CV.

```r
animals <- unique(df$animal_id)
afold   <- setNames(sample(rep(1:5, length.out = length(animals))), animals)
group_fold <- afold[as.character(df$animal_id)]   # leave-whole-animals-out CV
# compare to a naive random-row fold to see the optimism you would have believed
```

Two worked examples quantify the optimism: a layered-position task scored 0.71 m
under random-row CV but 0.86 to 1.92 m under leave-whole-path-out CV; a
condition-scoring task scored 0.752 balanced accuracy under random-row CV but 0.729
when whole animals were held out.

**Worked examples:**
[rogii-wellbore](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/rogii-wellbore/wildlife_translation/03_layer_model.R),
[s6e7-health](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/s6e7-health/wildlife_translation/02_model_condition.R).

---

## 8. Out-of-time evaluation for forecasts

**Ecological problem.** When forecasting counts forward (early warning, harvest
setting), in-range cross-validation overstates skill, because every validation
window still sits inside the training period.

**Technique.** Evaluate on a window strictly later than all training data, ideally
several such windows. Expect it to be meaningfully harder than in-range CV, and
report that harder number.

```r
Tmax  <- max(df$time_index)
test  <- df[df$time_index >  Tmax - H, ]              # truly future
inrng <- df[df$time_index >  Tmax - 2*H & df$time_index <= Tmax - H, ]
fit   <- df[df$time_index <= Tmax - H, ]              # everything before the future
```

In the worked example the true-future error was about 0.066 RMSLE worse than any
in-range window predicted, a gap in-range tools simply cannot show you.

**Worked example:**
[store-sales/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/store-sales/wildlife_translation/03_forecast_model.R).

---

## 9. Horizon-safe lag and rolling features

**Ecological problem.** To forecast counts H periods ahead, you will not have the
most recent H periods of data when the forecast is actually made. A lag shorter
than H uses information you will not have, so it inflates validation and fails in
deployment.

**Technique.** Shift every lag and rolling feature by at least the horizon.

```r
library(dplyr)
df <- df %>% arrange(site, species, time_index) %>%
  group_by(site, species) %>%
  mutate(lag_h  = lag(clog, H),           # H = forecast horizon
         lag_2h = lag(clog, 2 * H),
         ma_6   = as.numeric(stats::filter(clog, rep(1/6, 6), sides = 1)),
         rmean_6 = lag(ma_6, H)) %>%       # rolling mean, shifted by the horizon
  ungroup()
```

**Worked example:**
[store-sales/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/store-sales/wildlife_translation/02_features.R).

---

## 10. Extrapolation-safe temporal features

**Ecological problem.** Tree models cannot predict beyond the range of values they
saw in training. A raw time-index counter, a calendar year, or a monotonically
trending covariate will take unseen values in the forecast window, and the model
just returns its boundary value, which can mislead.

**Technique.** Encode seasonality cyclically (sin/cos), so it repeats into the
future instead of running off the end. Be suspicious of any feature whose
forecast-window values fall outside the training range.

```r
df$month_sin <- sin(2 * pi * df$month / 12)   # repeats every year
df$month_cos <- cos(2 * pi * df$month / 12)
# Prefer these over a raw time_index / year counter for the trend component.
```

On the source Kaggle competition, dropping a spurious trending covariate (oil
price) and moving to cyclical encodings improved the true-future score
substantially, even though in-range validation could not tell the difference.

**Worked example:**
[store-sales/wildlife_translation](https://github.com/bmwolf21/kaggle-ml-tutorials/blob/main/store-sales/wildlife_translation/02_features.R).
