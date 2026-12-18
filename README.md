# Synchronous Colorectal Cancer Prediction in Acute Diverticulitis

[![tests](https://github.com/izamaeta/colorectal-cancer-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/izamaeta/colorectal-cancer-ml/actions/workflows/tests.yml)

Machine learning pipelines that estimate the risk of synchronous colorectal cancer
in patients presenting with acute diverticulitis, from routinely available clinical
and abdominal CT variables.

Biruni University Computer Engineering graduation project.
A manuscript based on this work is under review.

![Pipeline](docs/figures/pipeline.png)

## Models

Three models are trained on the same stratified 70/30 split and evaluated the same way:

| Model | Folder |
|---|---|
| Logistic regression (L2) | `models/lr` |
| Lasso (L1 logistic regression) | `models/lasso` |
| Random forest | `models/rf` |

Each model runs in four stages:

1. **Baseline**: untuned model, 5-fold stratified CV on the training set, test metrics at 0.5 and the Youden threshold.
2. **Tuning and calibration**: grid search on CV ROC AUC, then uncalibrated vs sigmoid vs isotonic calibration compared by Brier score.
3. **Statistics**: 1000-iteration bootstrap CIs, Wilson CIs for sensitivity and specificity, ROC confidence band, decision curve analysis.
4. **Explainability**: SHAP global importance, beeswarm and dependence plots, waterfall plots for a true positive, a false positive and a false negative.

`models/compare/feature_importance.py` compares SHAP importance across the three models.

Design choices are explained in [docs/design.md](docs/design.md).

## Repository layout

```
src/crc/          shared package: config, data split, estimators, metrics, statistics, plots, SHAP
models/lr/        stage1_baseline.py ... stage4_explainability.py
models/lasso/
models/rf/
models/compare/   cross-model comparison
scripts/          synthetic data generator, run_all.sh
tests/            pytest suite on synthetic data
.github/          CI workflow
data/             local only, see data/README.md
docs/design.md    rationale for the methodological choices
docs/figures/     figures shown in this README
```

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# real data (not included): data/standartize_veri.xlsx
bash scripts/run_all.sh

# or a single stage
python models/rf/stage2_tuning_calibration.py --data data/standartize_veri.xlsx --out outputs

# without the treatment columns (see docs/design.md)
bash scripts/run_all.sh --drop-treatment --out outputs/no_treatment
```

Stages 3 and 4 read `outputs/<model>/stage2/best_params.json`, so run stage 2 first.
All results go to `outputs/<model>/<stage>/`, which is git-ignored.

The clinical data cannot be shared. To try the code, generate a random dataset with
the same schema (see [data/README.md](data/README.md)).

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests run every stage of every model on a small synthetic dataset, with and
without `--drop-treatment`. `CRC_QUICK=1` (set by the tests) cuts the bootstrap to
50 resamples and the random forest grid to four combinations.

## Data

Retrospective cohort of 265 patients with acute diverticulitis
(185 training, 80 held-out test).
18 features: age (z-score), sex, primary diagnosis, anatomical location and
treatment (one-hot), and five binary abdominal CT findings. Target: synchronous
colorectal cancer.
The column schema is in [data/README.md](data/README.md).

## Results

On the held-out test set (n = 80), all three models reached an AUROC between
0.845 and 0.866. Lasso kept only 5 of the 18 features.

| Logistic regression: ROC with bootstrap 95% CI | Logistic regression: decision curve |
|---|---|
| ![LR ROC](docs/figures/lr_roc_with_ci.png) | ![LR DCA](docs/figures/lr_decision_curve.png) |

| Random forest: SHAP beeswarm | Top-5 SHAP features across models |
|---|---|
| ![RF SHAP](docs/figures/rf_shap_beeswarm.png) | ![Top-5 importance](docs/figures/top5_importance_heatmap.png) |

## Limitations

- **Small test set:** the held-out set has 80 patients, 11 of them with cancer. Confidence intervals are wide, and the AUROC differences between the three models are not meaningful at this size.
- **Single centre, retrospective:** all patients come from one hospital and there is no external validation, so performance elsewhere is unknown.
- **Treatment variables:** logistic regression and random forest use treatment (`TEDAVİ_*`) as a predictor. Treatment is chosen after the diagnostic work-up, so it can carry information about the outcome. On the study data the Lasso penalty sets all treatment coefficients to zero. `--drop-treatment` reruns every model without them (see [docs/design.md](docs/design.md)).
- **Different thresholds in the waterfall plots:** logistic regression picks its SHAP waterfall cases at 0.5 on the uncalibrated model, while Lasso and random forest use the Youden threshold of the calibrated model.

## Credits

Biruni University Computer Engineering graduation project, supervised by
Dr. Perihan Pehlivanoğlu.
Team: Ahmet Ata Özdemir (project lead), Ömer Faruk Gündoğdu, Metehan Çelik.

## Requirements

Python 3.10+, scikit-learn (1.4 to 1.7), shap, pandas, numpy, scipy, matplotlib, openpyxl.
