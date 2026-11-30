import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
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

print("Original dataset shape:", data.shape)


# ==========================================
# 2. REMOVE ID AND SEPARATE TARGET
# ==========================================

data = data.drop(columns=["Loan_ID"])

data = data.dropna(subset=["Loan_Status"])

X = data.drop(columns=["Loan_Status"]).copy()

y = data["Loan_Status"].map({
    "N": 0,
    "Y": 1
})

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

# Total income of applicant and coapplicant
X["TotalIncome"] = (
    X["ApplicantIncome"] + X["CoapplicantIncome"]
)

# Loan amount relative to total income
X["LoanToIncomeRatio"] = (
    X["LoanAmount"] / X["TotalIncome"].replace(0, float("nan"))
)

# Convert dependents into a numerical value
dependents_numeric = (
    X["Dependents"]
    .replace("3+", "3")
)

dependents_numeric = pd.to_numeric(
    dependents_numeric,
    errors="coerce"
)

# Income relative to the number of dependents
X["IncomePerDependent"] = (
    X["TotalIncome"] / (dependents_numeric + 1)
)

# Loan burden category based on the loan-to-income ratio
X["LoanBurdenCategory"] = pd.cut(
    X["LoanToIncomeRatio"],
    bins=[-float("inf"), 0.2, 0.5, float("inf")],
    labels=["Low", "Medium", "High"]
)

print("\nNew features added:")
print([
    "TotalIncome",
    "LoanToIncomeRatio",
    "IncomePerDependent",
    "LoanBurdenCategory"
])

print("\nUpdated dataset shape:", X.shape)


# ==========================================
# 3. IDENTIFY COLUMN TYPES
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
# 4. PREPROCESSING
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
# 5. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 6. RANDOM FOREST
# ==========================================

rf_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight=None
    ))
])


# ==========================================
# 7. XGBOOST
# ==========================================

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
# 8. SOFT-VOTING ENSEMBLE
# ==========================================

ensemble_model = VotingClassifier(
    estimators=[
        ("random_forest", rf_model),
        ("xgboost", xgb_model)
    ],
    voting="soft"
)


# ==========================================
# 9. TRAIN AND EVALUATE MODELS
# ==========================================

models = {
    "Random Forest": rf_model,
    "XGBoost": xgb_model,
    "Soft Voting Ensemble": ensemble_model
}

results = []

for name, model in models.items():

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"ROC-AUC: {auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Rejected", "Approved"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )
    )

    results.append({
        "Model": name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "ROC-AUC": round(auc, 4)
    })


# ==========================================
# 10. COMPARE BASELINE MODELS
# ==========================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 45)
print("BASELINE MODEL COMPARISON")
print("=" * 45)

print(results_df.to_string(index=False))

results_df.to_csv("baseline_results.csv", index=False)

print("\nResults saved to baseline_results.csv")