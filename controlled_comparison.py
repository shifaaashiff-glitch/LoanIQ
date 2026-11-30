import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score

from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTENC

RANDOM_STATE = 42
DATA_PATH = "dataset/train_u6lujuX_CVtuZ9i.csv"


def add_features(data):
    data = data.copy()

    data["TotalIncome"] = (
        data["ApplicantIncome"] + data["CoapplicantIncome"]
    )

    data["LoanToIncomeRatio"] = (
        data["LoanAmount"] / data["TotalIncome"].replace(0, np.nan)
    )

    dependents = data["Dependents"].replace("3+", "3")
    dependents = pd.to_numeric(dependents, errors="coerce")

    data["IncomePerDependent"] = (
        data["TotalIncome"] / (dependents + 1)
    )

    data["LoanBurdenCategory"] = pd.cut(
        data["LoanToIncomeRatio"],
        bins=[-np.inf, 0.2, 0.5, np.inf],
        labels=["Low", "Medium", "High"]
    )

    return data


def build_preprocessor(categorical, numerical):
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    return ColumnTransformer([
        ("cat", categorical_pipeline, categorical),
        ("num", numerical_pipeline, numerical)
    ])


def evaluate(name, y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_true, predictions)
    auc = roc_auc_score(y_true, probabilities)
    rejected_recall = recall_score(
        y_true, predictions, pos_label=0, zero_division=0
    )

    return {
        "Experiment": name,
        "Accuracy": round(accuracy * 100, 2),
        "ROC_AUC": round(auc, 4),
        "Rejected_Recall": round(rejected_recall * 100, 2)
    }


def main():
    data = pd.read_csv(DATA_PATH)
    data = data.drop(columns=["Loan_ID"], errors="ignore")
    data = data.dropna(subset=["Loan_Status"])

    y = data["Loan_Status"].map({"N": 0, "Y": 1})

    # Split the original records before feature engineering.
    X = data.drop(columns=["Loan_Status"])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.4,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    # Add features consistently to all splits.
    X_train = add_features(X_train)
    X_val = add_features(X_val)
    X_test = add_features(X_test)

    categorical = [
        "Gender", "Married", "Dependents", "Education",
        "Self_Employed", "Property_Area", "LoanBurdenCategory"
    ]

    numerical = [
        "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
        "Loan_Amount_Term", "Credit_History", "TotalIncome",
        "LoanToIncomeRatio", "IncomePerDependent"
    ]

    # Convert categorical values to strings for consistent encoding.
    for frame in [X_train, X_val, X_test]:
        frame["Dependents"] = (
            frame["Dependents"].replace("3+", "3")
        )

    preprocessor = build_preprocessor(categorical, numerical)

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        class_weight=None
    )

    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=1
    )

    results = []

    # Experiment 1: Original features, Random Forest.
    original_cat = categorical[:-1]
    original_num = numerical[:5]

    baseline_preprocessor = build_preprocessor(original_cat, original_num)

    baseline_rf = Pipeline([
        ("preprocessor", baseline_preprocessor),
        ("model", rf)
    ])
    baseline_rf.fit(X_train, y_train)

    baseline_probs = baseline_rf.predict_proba(
        X_test[original_cat + original_num]
    )[:, 1]

    results.append(evaluate(
        "Baseline Random Forest",
        y_test,
        baseline_probs
    ))

    # Experiment 2: Feature-engineered Random Forest.
    feature_rf = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ))
    ])
    feature_rf.fit(X_train, y_train)

    feature_probs = feature_rf.predict_proba(X_test)[:, 1]

    results.append(evaluate(
        "Feature Engineering",
        y_test,
        feature_probs
    ))

    # Experiment 3: Feature engineering + SMOTENC augmentation.
    # Fit imputers on training data only before resampling.
       # Experiment 3: Feature Engineering + SMOTENC

    # Start with original training features to avoid inconsistent
    # synthetic values for engineered features.
    original_cat = categorical[:-1]
    original_num = numerical[:5]

    cat_imputer = SimpleImputer(strategy="most_frequent")
    num_imputer = SimpleImputer(strategy="median")

    X_train_smote = X_train[original_cat + original_num].copy()
    X_test_original = X_test[original_cat + original_num].copy()

    X_train_smote[original_cat] = cat_imputer.fit_transform(
        X_train_smote[original_cat]
    )
    X_train_smote[original_num] = num_imputer.fit_transform(
        X_train_smote[original_num]
    )

    X_test_original[original_cat] = cat_imputer.transform(
        X_test_original[original_cat]
    )
    X_test_original[original_num] = num_imputer.transform(
        X_test_original[original_num]
    )

    X_train_smote["Dependents"] = (
        X_train_smote["Dependents"].replace("3+", "3").astype(str)
    )
    X_test_original["Dependents"] = (
        X_test_original["Dependents"].replace("3+", "3").astype(str)
    )

    categorical_indices = [
        X_train_smote.columns.get_loc(col) for col in original_cat
    ]

    smote = SMOTENC(
        categorical_features=categorical_indices,
        random_state=RANDOM_STATE,
        k_neighbors=3
    )

    X_resampled, y_resampled = smote.fit_resample(
        X_train_smote, y_train
    )

    # Recalculate engineered features after resampling.
    X_resampled = add_features(X_resampled)
    X_test_engineered = add_features(X_test_original)

    augmented_rf = Pipeline([
        ("preprocessor", build_preprocessor(categorical, numerical)),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        ))
    ])

    augmented_rf.fit(X_resampled, y_resampled)

    augmented_probs = augmented_rf.predict_proba(
        X_test_engineered
    )[:, 1]

    results.append(evaluate(
        "Feature Engineering + SMOTENC",
        y_test,
        augmented_probs
    ))


    # Experiment 4: Weighted RF + XGBoost ensemble.
    rf_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ))
    ])

    xgb_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=1
        ))
    ])

    rf_model.fit(X_train, y_train)
    xgb_model.fit(X_train, y_train)

    rf_val_probs = rf_model.predict_proba(X_val)[:, 1]
    xgb_val_probs = xgb_model.predict_proba(X_val)[:, 1]

    best_weight = None
    best_auc = -1

    for weight in [0.3, 0.4, 0.5, 0.6, 0.7]:
        combined_val = (
            weight * rf_val_probs +
            (1 - weight) * xgb_val_probs
        )

        auc = roc_auc_score(y_val, combined_val)

        if auc > best_auc:
            best_auc = auc
            best_weight = weight

    rf_test_probs = rf_model.predict_proba(X_test)[:, 1]
    xgb_test_probs = xgb_model.predict_proba(X_test)[:, 1]

    weighted_probs = (
        best_weight * rf_test_probs +
        (1 - best_weight) * xgb_test_probs
    )

    results.append(evaluate(
        f"Weighted Ensemble (RF={best_weight:.1f})",
        y_test,
        weighted_probs
    ))

    results_df = pd.DataFrame(results)
    results_df.to_csv("controlled_comparison_results.csv", index=False)

    print("\nTrain records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Test records:", len(X_test))
    print("\nControlled Comparison Results:")
    print(results_df.to_string(index=False))
    print("\nSaved results to controlled_comparison_results.csv")


if __name__ == "__main__":
    main()