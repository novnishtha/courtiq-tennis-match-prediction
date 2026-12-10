# Line-by-Line Explanation of `train_logistic_regression.py`

This document walks through [train_logistic_regression.py](file:///d:/yaya/PRIORITIES/JECRC/4th%20year/7%20sem/major%20project/code/tennis-match-prediction-system/train_logistic_regression.py) line by line.

---

## Lines 1–17: Docstring & Imports

- **Line 1:** `"""Train, tune on validation, and evaluate Logistic Regression baseline."""`  
  Module docstring describing the script's purpose.
- **Line 3:** `from __future__ import annotations`  
  Enables postponed evaluation of type annotations (PEP 563).
- **Line 5:** `import logging`  
  Standard library module for structured console logging.
- **Lines 7–8:** `import numpy as np` and `import pandas as pd`  
  Used for numerical rounding (`np.round`, `np.abs`) and building the feature-importance `DataFrame`.
- **Line 9:** `from sklearn.impute import SimpleImputer`  
  Fills missing values (`NaN`) in pre-match features (e.g., rolling stats for debut players) using the training median.
- **Line 10:** `from sklearn.linear_model import LogisticRegression`  
  Linear binary classifier that outputs calibrated win probabilities via the sigmoid function.
- **Line 11:** `from sklearn.metrics import log_loss`  
  Logarithmic loss (binary cross-entropy), used to select the best regularization strength on the validation set.
- **Line 12:** `from sklearn.pipeline import Pipeline`  
  Chains preprocessing (`SimpleImputer`, `StandardScaler`) and the classifier (`LogisticRegression`) into one object so transformations fit *only* on training data (preventing data leakage).
- **Line 13:** `from sklearn.preprocessing import StandardScaler`  
  Standardizes each feature to zero mean and unit variance, which is required for fair L2 regularization and comparable model coefficients.
- **Line 15:** `from src.config import RANDOM_SEED`  
  Imports the shared random seed (`42`) for reproducibility.
- **Line 16:** `from src.ml_common import load_and_split_data, save_model_artifacts`  
  Imports shared helpers to load the time-based splits and save the trained model, metrics, predictions, and plots.

---

## Lines 18–22: Logging Configuration

- **Lines 18–21:**
  ```python
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
  )
  ```
  Configures `INFO`-level logging with timestamp, severity, logger name, and message.
- **Line 22:** `logger = logging.getLogger("train_logistic_regression")`  
  Creates a named logger for this script.

---

## Lines 25–30: `main()` Setup & Tracking Variables

- **Line 25:** `def main() -> None:`  
  Main entry point function.
- **Line 26:** `splits = load_and_split_data()`  
  Loads `data/processed/match_features.csv`, one-hot encodes `surface` and `tourney_level`, and splits chronologically into:
  - Train (`2010–2021`): `splits.X_train`, `splits.y_train`
  - Validation (`2022–2023`): `splits.X_val`, `splits.y_val`
  - Test (`2024–2025`): `splits.X_test`, `splits.y_test`
- **Lines 28–30:**
  ```python
  best_model = None
  best_c = None
  best_val_loss = float("inf")
  ```
  Initializes variables to track the best-performing pipeline, its regularization parameter `C`, and the lowest validation log loss seen so far (starting at infinity).

---

## Lines 32–45: Hyperparameter Tuning Loop (Regularization `C`)

- **Line 32:** `for c_val in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0):`  
  Iterates over six inverse regularization strengths (`C`). Smaller `C` means stronger L2 regularization (shrinking coefficients toward 0 to reduce overfitting); larger `C` means weaker regularization.
- **Lines 33–37:**
  ```python
  pipe = Pipeline([
      ("imputer", SimpleImputer(strategy="median")),
      ("scaler", StandardScaler()),
      ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=RANDOM_SEED)),
  ])
  ```
  Builds a 3-step scikit-learn `Pipeline`:
  1. `"imputer"`: Replaces `NaN` values with each column's median.
  2. `"scaler"`: Standardizes features to mean `0`, std `1`.
  3. `"clf"`: Trains `LogisticRegression` with `C=c_val`, up to `1000` solver iterations, and fixed `random_state`.
- **Line 38:** `pipe.fit(splits.X_train, splits.y_train)`  
  Fits the imputer medians, scaler parameters, and logistic regression weights **strictly on the `2010–2021` training set**.
- **Line 39:** `val_prob = pipe.predict_proba(splits.X_val)[:, 1]`  
  Predicts win probabilities for Player 1 (`class 1`) on the `2022–2023` validation set (`[:, 1]` selects the positive-class column).
- **Line 40:** `loss = float(log_loss(splits.y_val, val_prob))`  
  Computes validation log loss for the current `C`.
- **Line 41:** `logger.info("C=%.3f -> Val LogLoss=%.4f", c_val, loss)`  
  Logs the validation log loss for this candidate `C`.
- **Lines 42–45:**
  ```python
  if loss < best_val_loss:
      best_val_loss = loss
      best_model = pipe
      best_c = c_val
  ```
  Updates `best_val_loss`, `best_model`, and `best_c` whenever a lower validation log loss is achieved.

---

## Lines 47–49: Final Evaluation on Validation & Test Splits

- **Line 47:** `assert best_model is not None`  
  Sanity check ensuring at least one model was selected.
- **Line 48:** `val_prob = best_model.predict_proba(splits.X_val)[:, 1]`  
  Recomputes validation probabilities using the winning pipeline.
- **Line 49:** `test_prob = best_model.predict_proba(splits.X_test)[:, 1]`  
  Evaluates the winning pipeline once on the held-out `2024–2025` test set to get unbiased test probabilities.

---

## Lines 51–60: Extracting Feature Coefficients & Importance

- **Line 51:** `coefs = best_model.named_steps["clf"].coef_[0]`  
  Extracts the learned 1D array of weights (`coef_[0]`) from the `"clf"` step inside the pipeline. Because features were standardized, larger `|coef|` means stronger influence on the prediction.
- **Lines 52–60:**
  ```python
  feat_imp = (
      pd.DataFrame({
          "feature": splits.feature_names,
          "coefficient": np.round(coefs, 5),
          "importance": np.round(np.abs(coefs), 5),
      })
      .sort_values("importance", ascending=False)
      .reset_index(drop=True)
  )
  ```
  Creates a `DataFrame` pairing each feature name with its signed `coefficient` (positive favors Player 1, negative favors Player 2) and absolute magnitude `importance`, sorted from most influential to least influential.

---

## Lines 62–76: Saving Artifacts & Printing Summary

- **Lines 62–71:**
  ```python
  summary = save_model_artifacts(
      model_slug="logistic_regression",
      model_display_name="Logistic Regression",
      model=best_model,
      splits=splits,
      val_prob=val_prob,
      test_prob=test_prob,
      feature_importance=feat_imp,
      best_params={"C": best_c},
  )
  ```
  Calls `save_model_artifacts(...)` from `src/ml_common.py`, which saves:
  - `models/logistic_regression/model.joblib` & `feature_names.json`
  - `reports/models/logistic_regression/metrics.json` (Validation, Test, and per-surface metrics)
  - `reports/models/logistic_regression/val_predictions.csv` & `test_predictions.csv`
  - `reports/models/logistic_regression/feature_importance.csv`
  - `reports/models/logistic_regression/figures/` (`roc_curve.png`, `confusion_and_calibration.png`, `top_features.png`)
- **Lines 73–76:**
  ```python
  print("\n=== LOGISTIC REGRESSION RESULTS ===")
  print(f"Best C: {best_c}")
  print(f"Validation (2022-2023): {summary['validation']}")
  print(f"Test (2024-2025):       {summary['test']}")
  ```
  Prints the chosen `C` and the Validation and Test metric dictionaries to stdout.

---

## Lines 79–80: Script Entry Point

- **Lines 79–80:**
  ```python
  if __name__ == "__main__":
      main()
  ```
  Ensures `main()` runs only when the file is executed directly (and not if imported by another module).
