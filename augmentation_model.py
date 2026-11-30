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

from imblearn.over_sampling import SMOTENC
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

print("Original dataset shape:", data.shape)


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

X["TotalIncome"] = (
    X["ApplicantIncome"] + X["CoapplicantIncome"]
)

X["LoanToIncomeRatio"] = (
    X["LoanAmount"] /
    X["TotalIncome"].replace(0, float("nan"))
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
    bins=[-float("inf"), 0.2, 0.5, float("inf")],
    labels=["Low", "Medium", "High"]
)

# Normalize the Dependents column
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
# 4. SPLIT ORIGINAL DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records before augmentation:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining class distribution before augmentation:")
print(y_train.value_counts().sort_index())


# ==========================================
# 5. IMPUTE MISSING VALUES
# ==========================================

categorical_imputer = SimpleImputer(strategy="most_frequent")
numerical_imputer = SimpleImputer(strategy="median")

X_train = X_train.copy()
X_test = X_test.copy()

X_train[categorical_columns] = categorical_imputer.fit_transform(
    X_train[categorical_columns]
)

X_test[categorical_columns] = categorical_imputer.transform(
    X_test[categorical_columns]
)

X_train[numerical_columns] = numerical_imputer.fit_transform(
    X_train[numerical_columns]
)

X_test[numerical_columns] = numerical_imputer.transform(
    X_test[numerical_columns]
)


# ==========================================
# 6. APPLY SMOTENC TO TRAINING DATA ONLY
# ==========================================

# SMOTENC requires categorical columns to be identified
# by their column positions.

categorical_indices = [
    X_train.columns.get_loc(column)
    for column in categorical_columns
]

sampler = SMOTENC(
    categorical_features=categorical_indices,
    random_state=42,
    k_neighbors=3
)

X_train_augmented, y_train_augmented = sampler.fit_resample(
    X_train,
    y_train
)

print("\nTraining records after augmentation:", len(X_train_augmented))

print("\nTraining class distribution after augmentation:")
print(pd.Series(y_train_augmented).value_counts().sort_index())


# ==========================================
# 7. ENCODE CATEGORICAL FEATURES
# ==========================================

preprocessor = ColumnTransformer([
    (
        "categorical",
        OneHotEncoder(handle_unknown="ignore"),
        categorical_columns
    ),
    (
        "numerical",
        "passthrough",
        numerical_columns
    )
])


# ==========================================
# 8. DEFINE MODELS
# ==========================================

rf_model = Pipeline([
    ("preprocessing", preprocessor),
    (
        "model",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    )
])

xgb_model = Pipeline([
    ("preprocessing", preprocessor),
    (
        "model",
        XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss",
            n_jobs=1
        )
    )
])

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
    "Augmented Random Forest": rf_model,
    "Augmented XGBoost": xgb_model,
    "Augmented Soft Voting Ensemble": ensemble_model
}

results = []

for name, model in models.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    model.fit(X_train_augmented, y_train_augmented)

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
# 10. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 50)
print("DATA AUGMENTATION EXPERIMENT RESULTS")
print("=" * 50)

print(results_df.to_string(index=False))

results_df.to_csv(
    "augmentation_results.csv",
    index=False
)

print("\nResults saved to augmentation_results.csv")