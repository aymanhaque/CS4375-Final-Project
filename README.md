# CS437 Final Project: Bankruptcy Predictor

## Setup

From the repository root, create a virtual environment with Python 3.14 and install the dependencies.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Verify the data and run cross-validation

```bash
python -m src.verify_data
python -m src.run_experiments
```

The first command checks the saved train/test split. The second runs 10-fold cross-validation on `data/train.csv` and writes metrics and predictions under `results/`.

## Run the final test

```bash
config=results/settings/approved_final_classifiers.json
python -m src.evaluate_final_models --final-config "$config"
python -m src.mcnemar_test --final-config "$config"
```

The evaluation trains the approved models on `data/train.csv` and scores them on `data/test.csv`. The second command runs paired statistical tests on the saved predictions. See `results/tables/combined_final_test_comparison.csv` and `results/tables/combined_mcnemar_results.csv`.

## Project Report

[Read the project report](https://docs.google.com/document/d/1uKCzh4eaDHswmqfOHJLRY8Bgvue2kHzQ2AHDkUiPHmY/edit?usp=sharing)
