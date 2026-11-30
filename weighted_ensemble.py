import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATASET
# ==========================================

data = pd.read_csv("dataset/train_u6lujuX_CVtuZ9i.csv")

data = data.drop(columns=["Loan_ID"])
data = data.dropna(subset=["Loan_Status"])

X = data.drop(columns=["Loan_Status"]).copy()

y = data["Loan_Status"].map({
    "N": 0,
    "Y": 1
})


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

X["TotalIncome"] = (
    X["ApplicantIncome"] + X["CoapplicantIncome"]
)

X["LoanToIncomeRatio"] = (
    X["LoanAmount"] /
    X["TotalIncome"].replace(0, np.nan)
)

dependents_numeric = pd.to_numeric(
    X["Dependents"].replace("3+", "3"),
    errors="coerce"
)

X["IncomePerDependent"] = (
    X["TotalIncome"] / (dependents_numeric + 1)
)

X["LoanBurdenCategory"] = pd.cut(
    X["LoanToIncomeRatio"],
    bins=[-np.inf, 0.2, 0.5, np.inf],
    labels=["Low", "Medium", "High"]
)

X["Dependents"] = X["Dependents"].replace("3+", "3")


# ==========================================
# 3. DEFINE COLUMN TYPES
# ==========================================

categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "LoanBurdenCategory"
]

numerical_columns = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "TotalIncome",
    "LoanToIncomeRatio",
    "IncomePerDependent"
]


# ==========================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

X_development, X_test, y_development, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_validation, y_train, y_validation = train_test_split(
    X_development,
    y_development,
    test_size=0.25,
    random_state=42,
    stratify=y_development
)

print("Training records:", len(X_train))
print("Validation records:", len(X_validation))
print("Testing records:", len(X_test))


# ==========================================
# 5. PREPROCESSING
# ==========================================

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

preprocessor = ColumnTransformer([
    ("categorical", categorical_pipeline, categorical_columns),
    ("numerical", numerical_pipeline, numerical_columns)
])


# ==========================================
# 6. DEFINE BASE MODELS
# ==========================================

rf_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

xgb_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
        n_jobs=1
    ))
])


# ==========================================
# 7. TRAIN MODELS
# ==========================================

print("\nTraining Random Forest...")
rf_model.fit(X_train, y_train)

print("Training XGBoost...")
xgb_model.fit(X_train, y_train)


# ==========================================
# 8. GET VALIDATION PROBABILITIES
# ==========================================

rf_validation_prob = rf_model.predict_proba(
    X_validation
)[:, 1]

xgb_validation_prob = xgb_model.predict_proba(
    X_validation
)[:, 1]


# ==========================================
# 9. SELECT WEIGHTS USING VALIDATION DATA
# ==========================================

weight_combinations = [
    (0.50, 0.50),
    (0.60, 0.40),
    (0.70, 0.30),
    (0.40, 0.60)
]

weight_results = []

for rf_weight, xgb_weight in weight_combinations:

    combined_prob = (
        rf_weight * rf_validation_prob
        + xgb_weight * xgb_validation_prob
    )

    validation_predictions = (
        combined_prob >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_validation,
        validation_predictions
    )

    auc = roc_auc_score(
        y_validation,
        combined_prob
    )

    weight_results.append({
        "RF Weight": rf_weight,
        "XGBoost Weight": xgb_weight,
        "Validation Accuracy (%)": round(accuracy * 100, 2),
        "Validation ROC-AUC": round(auc, 4)
    })


# Select the weights using validation ROC-AUC
weight_results_df = pd.DataFrame(weight_results)

print("\nVALIDATION WEIGHT COMPARISON")
print(weight_results_df.to_string(index=False))

best_index = weight_results_df["Validation ROC-AUC"].idxmax()

best_rf_weight = weight_results_df.loc[
    best_index, "RF Weight"
]

best_xgb_weight = weight_results_df.loc[
    best_index, "XGBoost Weight"
]

print("\nSelected Random Forest weight:", best_rf_weight)
print("Selected XGBoost weight:", best_xgb_weight)


# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

rf_test_prob = rf_model.predict_proba(X_test)[:, 1]
xgb_test_prob = xgb_model.predict_proba(X_test)[:, 1]

final_probabilities = (
    best_rf_weight * rf_test_prob
    + best_xgb_weight * xgb_test_prob
)

final_predictions = (
    final_probabilities >= 0.5
).astype(int)

accuracy = accuracy_score(y_test, final_predictions)
auc = roc_auc_score(y_test, final_probabilities)

print("\n" + "=" * 45)
print("WEIGHTED ENSEMBLE TEST RESULTS")
print("=" * 45)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"ROC-AUC: {auc:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        final_predictions,
        labels=[0, 1],
        target_names=["Rejected", "Approved"],
        zero_division=0
    )
)

print("Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        final_predictions,
        labels=[0, 1]
    )
)


# ==========================================
# 11. SAVE RESULTS
# ==========================================

weight_results_df.to_csv(
    "weight_selection_results.csv",
    index=False
)

final_results = pd.DataFrame([{
    "Model": "Validation-Selected Weighted Ensemble",
    "Random Forest Weight": best_rf_weight,
    "XGBoost Weight": best_xgb_weight,
    "Accuracy (%)": round(accuracy * 100, 2),
    "ROC-AUC": round(auc, 4)
}])

final_results.to_csv(
    "weighted_ensemble_results.csv",
    index=False
)

print("\nSaved:")
print("weight_selection_results.csv")
print("weighted_ensemble_results.csv")