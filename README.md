# CS4375 Final Project: Bankruptcy Prediction from Financial Ratios

**Team:** Nicole Maing, Muhd Ayman Haque

**Report:** [Project Report](https://docs.google.com/document/d/1uKCzh4eaDHswmqfOHJLRY8Bgvue2kHzQ2AHDkUiPHmY/edit?usp=sharing)

We predict whether a Taiwanese company will go bankrupt from 94 financial ratios, and compare
linear regression, logistic regression, Gaussian naive Bayes, random forest (bagging),
XGBoost (boosting), a linear SVM and a small neural network (MLP) against a majority-class
baseline. Only 3.2% of companies are bankrupt, so models are compared on F1, recall,
precision and average precision (PR-AUC) rather than accuracy.

---

## 1. Setup

Requires Python 3.13. Create a virtual environment and install the pinned versions:

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Use these exact versions.** Random forest results depend on the scikit-learn version:
with scikit-learn 1.6 instead of 1.10, the random forest's test F1 changes from 0.449 to 0.459.

Run every command below **from the project root folder**.

---

## 2. Data

- **Source:** [Taiwanese Bankruptcy Prediction, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction)
  (6,819 companies, 95 financial ratios, label `Bankrupt?`).
- **Included:** the raw file `data/taiwanese_bankruptcy_data.csv` and the split files
  `data/train.csv` / `data/test.csv`, so no download is needed.
- **Split** (`data/dataSplit.py`):
  - strips the leading spaces from the column names;
  - drops the constant column `Net Income Flag`, leaving 94 features;
  - makes a stratified 70/30 split with `random_state=42`.

| Set   | Companies | Bankrupt    |
|-------|-----------|-------------|
| Train | 4,773     | 154 (3.23%) |
| Test  | 2,046     | 66 (3.23%)  |

To recreate and check the split:

```bash
python data/dataSplit.py
python -m src.verify_data          # checks train.csv / test.csv match the split exactly
```

---

## 3. How to run

Saved results are already in `results/`, so you only need to run what you want to reproduce.
Run the steps in this order, because later experiments read earlier results.

| Step | Command | Experiments | Time |
|------|---------|-------------|------|
| Data exploration | `python -m src.preprocess` | — | seconds |
| Baselines (all 9 models, before tuning) | `python -m src.run_experiments` | 0–4 | ~10 s |
| Linear regression tuning | `python -m src.analyze_linear_regression --experiment preprocessing`<br>`... --experiment combined`<br>`... --experiment threshold` | 5–8 | ~10 s |
| Linear regression numerical diagnostics | `python -m src.diagnose_linear_regression` | — | seconds |
| Logistic regression tuning | `python -m src.analyze_logistic_regression --experiment preprocessing`<br>`... regularization` / `... weights` / `... threshold` | 9–13 | ~45 s |
| Naive Bayes tuning | `python -m src.analyze_naive_bayes --experiment preprocessing`<br>`... smoothing` / `... threshold` | 14–16 | ~20 s |
| Random forest tuning | `python -m src.analyze_random_forest --experiment hyperparameters`<br>`... weights` / `... threshold` | 17–19 | ~50 s |
| Robustness to cross-validation seed | `python -m src.robustness` | 20 | ~15 s |
| **Final held-out test evaluation** | `python -m src.evaluate_final_models` | 21 | seconds |
| Fixed settings on 10 train/test splits | `python -m src.repeated_splits` | 22 | ~10 s |
| Re-tuned (nested) evaluation on 10 splits | `python -m src.nested_repeated_splits` | 23 | ~7 min |
| McNemar's test between models | `python -m src.mcnemar_test` | 24 | seconds |
| **Summary of all key results** (read-only) | `python -m src.summarize_results` | — | seconds |
| Learning curves (under/overfitting) | `python -m src.learning_curves` | 25 | ~25 s |
| Report figures (`results/figures/report/`) | `python -m src.report_figures` | — | ~15 s |
| Exploration figures and tables | `python -m src.visualizations` | — | ~10 s |

Times are measured with saved results available. On a completely fresh run, the tuning steps
add about 2 minutes in total.

**Saved results and settings receipts:**
- Each tuning run saves its fold results to `results/tables/*_cv.csv` and
  `results/predictions/*_predictions.csv`, plus the model's exact settings to
  `results/settings/*.json`.
- On the next run, a saved result is reused only if the model's current settings match its
  receipt. Otherwise the model is retrained automatically.

---

## 4. Method

- **Model selection on training data only.**
  - Every setting (preprocessing, regularization, class weights, decision threshold) is chosen
    with 10-fold stratified cross-validation on `train.csv`.
  - Preprocessing (correlation filter, quantile clipping, scaling) sits inside a scikit-learn
    `Pipeline`, so it is learned from each training fold only.
- **One look at the test set.**
  - `test.csv` is used once, in Experiment 21, after all choices were fixed.
  - Experiments 22–23 repeat the evaluation on 10 different train/test splits. Experiment 23
    re-tunes every model inside each split (nested evaluation), so none of its 10 test sets
    influences any choice.
- **Statistical comparison.**
  - McNemar's exact test is run on every pair of final models.
  - It is run on all test companies, on bankrupt companies only (recall) and on healthy
    companies only (false alarms).
  - p-values are Holm-corrected for multiple comparisons.

---

## 5. Main results

**Held-out test set** (`results/tables/nicole_final_test_comparison.csv`, 66 bankrupt companies):

| Model | Threshold | Recall | Precision | F1 | ROC-AUC | Avg. precision |
|-------|-----------|--------|-----------|------|---------|----------------|
| Linear regression | 0.22 | 0.515 | 0.415 | 0.459 | 0.947 | 0.380 |
| Random forest | 0.50 | 0.530 | 0.389 | 0.449 | 0.949 | 0.447 |
| Logistic regression | 0.21 | 0.485 | 0.364 | 0.416 | 0.936 | 0.361 |
| Gaussian naive Bayes | log-odds 17 | 0.591 | 0.317 | 0.413 | 0.922 | 0.419 |
| Majority baseline | — | 0.000 | 0.000 | 0.000 | 0.500 | 0.032 |

**Nested evaluation over 10 splits** (`results/tables/nested_split_summary.csv`), F1 mean ± std:

| Model | F1 |
|-------|----|
| Random forest | 0.465 ± 0.041 |
| Linear regression | 0.448 ± 0.044 |
| Logistic regression | 0.436 ± 0.049 |
| Gaussian naive Bayes | 0.397 ± 0.037 |

**McNemar's test** (`results/tables/mcnemar_results.csv`):
- All four models catch significantly more bankruptcies than the baseline.
- No model catches significantly more bankruptcies than another.
- Naive Bayes raises significantly more false alarms than the other three models.

The top three models are therefore statistically tied on this test set.

**Muhd's models** were tuned with 10-fold CV (settings, class weights and threshold; see
`src/analyze_xgb.py`, `src/analyze_mlp.py`, `src/analyze_svm.py` and their tables). Best CV F1:
XGBoost 0.486, linear SVM 0.447, MLP 0.446. They are included in the combined test,
robustness and McNemar comparisons (`results/tables/combined_*.csv`): on the test set XGBoost
has the best F1 (0.472), but McNemar's test finds no significant difference between any two
models in bankruptcies caught.

---

## 6. Repository layout

```
data/            raw data, train/test split, dataSplit.py
models/          model definitions (create_* functions; Muhd's train_* functions for MLP, SVM, XGBoost)
src/             experiments, evaluation, statistics and figures
  metrics.py, experiment_utils.py, transformers.py   shared helpers
results/
  figures/       report figures (class balance, outliers, correlations, ROC/PR curves, confusion matrices)
  tables/        per-experiment tables (CSV)
  predictions/   per-company predictions for every model and fold
  settings/      settings receipts used to decide when to reuse saved results
  logs/          console output of each experiment
```

---

## 7. Contributions

- **Nicole Maing:**
  - data exploration and preprocessing;
  - linear regression, logistic regression, naive Bayes and random forest (Experiments 0–21);
  - repeated-split and nested evaluation;
  - McNemar's test, figures and tables.
- **Muhd Ayman Haque:**
  - project setup and data split;
  - XGBoost, linear SVM and MLP.

## 8. Use of AI tools

AI assistance (Claude) was used for explanations, code review and parts of the code.
See the AI prompt log for the details.

---

## Final test with all models (Muhd's combined evaluation)

```bash
config=results/settings/approved_final_classifiers.json
python -m src.evaluate_final_models --final-config "$config"
python -m src.mcnemar_test --final-config "$config"
python -m src.mcnemar_visualization
```

The evaluation trains the approved models on `data/train.csv`, scores them on `data/test.csv`, and runs
paired McNemar tests on the saved predictions. See `results/tables/combined_final_test_comparison.csv`
and `results/tables/combined_mcnemar_results.csv`.
