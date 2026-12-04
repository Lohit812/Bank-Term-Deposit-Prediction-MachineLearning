# Bank Term-Deposit Prediction

Predicts whether a bank client will subscribe to a term deposit after a marketing call, and compares single
models with stacking and boosting ensembles.

| | |
|---|---|
| **Data** | UCI Bank Marketing (`bank-full.csv`, 45,211 clients, not included); 11.7% subscribed |
| **Tools** | Python, pandas, scikit-learn, XGBoost, CatBoost, Plotly, Seaborn |
| **Year** | 2025 |

## Approach

1. Dropped the `housing` and `loan` columns and explored the data with plots.
2. Balanced the classes to 17,000 each: random undersampling of "no", random **oversampling with replacement** of
   "yes".
3. Label- and one-hot-encoded the categorical features, then made an 80/20 split and standardised.
4. Trained logistic regression, a decision tree, random forest, CatBoost, XGBoost, an MLP neural network and
   k-nearest neighbours, then stacked and boosted combinations.

## Results (as printed in the notebook)

| Model | Accuracy |
|---|---|
| Random forest on boosted features | 94.4% |
| Stacked model | 94.1% |
| Ensemble | 94.0% |
| Decision tree | 92.5% |
| KNN on boosted features | 91.7% |
| ANN on boosted features | 91.2% |
| CatBoost | 90.1% |
| Logistic regression | 83% |

## Limitations: read before using these numbers

- **Duplicated rows across the split.** The "yes" class was oversampled with replacement *before* the train–test
  split, so copies of the same client can appear in both sets. That inflates test accuracy.
- **`duration` leaks the outcome.** The dataset's own documentation notes that call duration is known only after
  the call, and is strongly tied to the result. It should be excluded for a realistic model.
- **Balanced test set.** The test set is 50/50, but real campaigns see about 12% "yes", so accuracy here does not
  reflect deployment performance.

A fair re-evaluation would split first, resample only the training set, drop `duration`, and report precision,
recall and ROC-AUC on the natural class balance.

## Contents

| File | What it is |
|---|---|
| `BM_latest.ipynb` | The full analysis, with outputs |

## Running it

Download `bank-full.csv` from the UCI Machine Learning Repository (Bank Marketing) and update `file_path` in the
notebook.
