# Design notes

## Split and class imbalance

- One stratified 70/30 split (`random_state=42`) is shared by every model and stage, so test results are directly comparable.
- Tumors are a small minority, so every model uses `class_weight="balanced"` instead of resampling.
- Hyperparameters are chosen by 5-fold stratified CV on the training set only, scored by ROC AUC.

## Treatment variables

- Treatment (`TEDAVİ_*`) is decided after the diagnostic work-up and can reflect the clinician's suspicion of malignancy, so as a predictor it may leak outcome information.
- On the study data the final Lasso sets every treatment coefficient to zero; logistic regression and random forest keep them.
- `--drop-treatment` removes these columns in every stage, so all three models can be rerun and compared without them. Use a separate `--out` directory to keep both runs.

## Threshold

- With a rare positive class, 0.5 on a balanced or calibrated model misses most tumors.
- Every stage reports both 0.5 and the Youden threshold (max sensitivity + specificity - 1). Clinical interpretation uses Youden, because missing a tumor costs more than a false alarm.

## Calibration

- Balanced class weights distort predicted probabilities, so stage 2 compares the uncalibrated model with sigmoid (Platt) and isotonic calibration (`CalibratedClassifierCV`, 5 folds; shuffled stratified folds for the random forest).
- The method with the lowest Brier score is kept for logistic regression and random forest.
- Calibration plots use quantile bins: 10 for logistic regression, 5 for Lasso and random forest.

## Lasso C

- The grid optimum and the final C are reported separately. The final model uses `C=0.1` with sigmoid calibration (`--C`, `--calibration`): a sparser model chosen deliberately over the grid optimum for parsimony and interpretability.
- `c_robustness.csv` and the regularization path show how many features stay active at each C.

## Uncertainty

- 1000 bootstrap resamples of the test set give percentile CIs for every metric.
- Each model keeps its original resampling scheme (`stats.bootstrap_indices`): `generator` (logistic regression), `randint` (Lasso) and `stratified` (random forest). The non-stratified schemes skip single-class resamples.
- With few positives the sensitivity distribution can collapse to a handful of values. When fewer than 10 valid draws remain the CI is flagged, and Wilson score intervals for sensitivity and specificity are reported as the primary interval.
- The ROC confidence band is computed the same way for all models: TPR interpolated on a 100-point FPR grid, pointwise 2.5 / 97.5 percentiles.

## Decision curve analysis

- Net benefit is computed for threshold probabilities 0.01 to 0.50 against treat-all and treat-none.
- The beneficial range is where the model beats both references.

## Explainability

- SHAP is computed on the uncalibrated model. Sigmoid and isotonic calibration are monotone, so they do not change the ranking of patients or the direction of feature effects.
- Linear models use `LinearExplainer` on standardized features (interventional, full training set as background); the random forest uses `TreeExplainer` on the positive class.
- Waterfall cases: the most confident true positive, the most confident false positive and the lowest-probability false negative. Lasso and random forest classify at the Youden threshold of the calibrated model; logistic regression uses 0.5 on the uncalibrated model and falls back to the highest-probability positive or negative when a group is empty.
- The cross-model comparison reads each model's `shap_importance.csv`, so it always reflects the current run.
