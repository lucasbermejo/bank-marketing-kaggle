# Bank Marketing – Kaggle Competition (Gradient Boosting)

Predicting whether a client will subscribe to a term deposit after a bank telemarketing call.
Team project for the course *Machine Learning (APAU)*, BSc in Data Engineering and Systems, Universidad Politécnica de Madrid (2026-27), run as an in-class Kaggle competition.

**Final result: 0.795 macro F1 on the private leaderboard** (ensemble of Gradient Boosting + Decision Tree + SVM).

> The notebooks are written in Spanish.

## Problem

- **Data:** ~36,000 calls from a Portuguese bank's telemarketing campaigns (2008-2010), based on the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro et al., 2014).
- **Target:** `Expected` (1 = the client subscribed). Only ~11% positives.
- **Metric:** macro F1. Predicting all zeros gives 88.8% accuracy but only 0.47 macro F1, so the decision threshold matters.
- **Constraint:** the assigned ("secret") algorithm was `GradientBoostingClassifier`, compared against a decision tree and a geometric model (SVM / k-NN).

## Approach

1. **EDA and hypotheses:** each hypothesis checked with per-feature AUC and success-rate plots; adversarial validation to confirm train and test share the same distribution.
2. **Validation:** stratified 5-fold CV with the same folds for every model, out-of-fold predictions and threshold tuning on macro F1.
3. **Feature engineering:** the macroeconomic columns identify the month/year of each call, which enabled call-volume features and out-of-fold target encoding of the day (the 2nd most important feature).
4. **Gradient Boosting tuning:** depth vs. number of trees, Optuna search (fANOVA importances), learning-rate / n_estimators trade-off, averaging over 5 seeds, and ablations (`exponential` vs `log_loss` loss, pruning).
5. **Comparison and ensemble:** LightGBM, XGBoost and CatBoost (all within noise of the tuned GBC), then a logit-space weighted ensemble.
6. **A realistic model without `duration`:** call duration carries most of the signal but is unknown before the call, so we also report the model without it.

## Results

| # | Model | CV macro F1 | Public LB | Private LB |
|---|---|---|---|---|
| 1 | GBC (depth 4, 200 trees) + new features | 0.8054 | 0.8245 | 0.7917 |
| 2 | Tuned GBC, 5-seed average | 0.8079 | 0.8192 | 0.7945 |
| 3 | Pruned decision tree | 0.7976 | 0.8172 | 0.7924 |
| 4 | **Ensemble GBC 0.90 + tree 0.05 + SVM 0.05** | **0.8080** | 0.8202 | **0.7951** |
| 5 | SVM (RBF kernel) | 0.7889 | 0.7915 | 0.7789 |
| 6 | GBC without `duration` (reference) | 0.7180 | 0.7267 | 0.6939 |

The public leaderboard was misleading (submission 1 ranked first there and last of the four good models on the private one), while CV ranked the models correctly. All decisions were made on cross-validation.

## Repository

| File | Contents |
|---|---|
| `bank_marketing_competition.ipynb` | Final submitted notebook: self-contained, about 10 min to run |
| `extended_experiments.ipynb` | Full experiment log: Optuna, LightGBM / XGBoost / CatBoost, ablations, permutation importance |
| `out/` | Cached results of the long experiments (Optuna study, grids, experiment registry). `extended_experiments.ipynb` reads them when `RECALCULAR = False` |

## How to run

```bash
pip install -r requirements.txt
```

Put `train.csv`, `test_nolabel.csv` and `sample_submission.csv` in `data/` (the competition files are not redistributed here), then *Restart & Run All*. The notebook writes the submission CSVs to `submissions/`.

## Team

Alberto, Álvaro, Lucas Bermejo Martín, David and Salvador.
