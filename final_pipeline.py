import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.inspection import permutation_importance
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    make_scorer,
    balanced_accuracy_score
)

from xgboost import XGBClassifier


# CONFIGURATION

DATA_PATH = "dataset/train_u6lujuX_CVtuZ9i.csv"
TARGET = "Loan_Status"
RANDOM_STATE = 42


# FEATURE GROUPS

CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]

NUMERICAL_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]


# DATA LOADING

def load_dataset():
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Loan_ID", TARGET])
    y = df[TARGET].map({"N": 0, "Y": 1})

    return X, y


# PREPROCESSING

def build_preprocessor():
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


# RANDOM FOREST

def build_random_forest():
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    return model


# XGBOOST

def build_xgboost():
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    return model


# MODEL EVALUATION

def evaluate_model(model, X_test, y_test, model_name):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"\n{model_name} RESULTS")
    print("=" * 40)

    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
    print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Rejected", "Approved"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # STRATIFIED 5-FOLD CROSS-VALIDATION

def perform_cross_validation(X, y):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "rejected_recall": make_scorer(recall_score, pos_label=0),
    "balanced_accuracy": "balanced_accuracy"
}

    models = {
        "Random Forest": build_random_forest(),
        "XGBoost": build_xgboost()
    }

    cv_results = []

    for model_name, model in models.items():

        print(f"\nCROSS-VALIDATION: {model_name}")
        print("-" * 45)

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        result = {
            "Model": model_name,
            "Accuracy Mean": scores["test_accuracy"].mean(),
            "Accuracy Std": scores["test_accuracy"].std(),
            "Precision Mean": scores["test_precision"].mean(),
            "Recall Mean": scores["test_recall"].mean(),
            "F1 Mean": scores["test_f1"].mean(),
            "ROC-AUC Mean": scores["test_roc_auc"].mean()
        }

        cv_results.append(result)

        for metric in scoring:
            values = scores[f"test_{metric}"]

            print(
                f"{metric.upper()}: "
                f"{values.mean():.4f} "
                f"+/- {values.std():.4f}"
            )

    cv_df = pd.DataFrame(cv_results)

    cv_df.to_csv(
        "cross_validation_results.csv",
        index=False
    )

    print("\nCross-validation results saved successfully.")

# GENDER FAIRNESS EVALUATION

def evaluate_gender_fairness(models, X_test, y_test):

    fairness_results = []

    gender_groups = X_test["Gender"].fillna("Unknown")

    for model_name, model in models.items():

        predictions = pd.Series(
            model.predict(X_test),
            index=X_test.index
        )

        print(f"\nGENDER FAIRNESS: {model_name}")
        print("=" * 55)

        for group in gender_groups.unique():

            mask = gender_groups == group

            actual = y_test.loc[mask]
            predicted = predictions.loc[mask]

            total = len(actual)

            approved_count = (predicted == 1).sum()
            rejected_count = (predicted == 0).sum()

            actual_approved = (actual == 1).sum()
            actual_rejected = (actual == 0).sum()

            approval_rate = approved_count / total if total else 0

            approved_recall = (
                ((actual == 1) & (predicted == 1)).sum()
                / actual_approved
                if actual_approved else 0
            )

            rejected_recall = (
                ((actual == 0) & (predicted == 0)).sum()
                / actual_rejected
                if actual_rejected else 0
            )

            print(f"\nGroup: {group}")
            print("Total applicants:", total)
            print("Predicted approval rate:", round(approval_rate, 4))
            print("Approved recall:", round(approved_recall, 4))
            print("Rejected recall:", round(rejected_recall, 4))

            fairness_results.append({
                "Model": model_name,
                "Gender": group,
                "Total Applicants": total,
                "Predicted Approval Rate": approval_rate,
                "Approved Recall": approved_recall,
                "Rejected Recall": rejected_recall
            })

    fairness_df = pd.DataFrame(fairness_results)

    fairness_df.to_csv(
        "gender_fairness_results.csv",
        index=False
    )

    print("\nGender fairness results saved successfully.")
# PERMUTATION FEATURE IMPORTANCE

def evaluate_feature_importance(models, X_test, y_test):

    importance_results = []

    for model_name, model in models.items():

        print(f"\nFEATURE IMPORTANCE: {model_name}")
        print("=" * 50)

        importance = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="balanced_accuracy",
            n_repeats=20,
            random_state=RANDOM_STATE,
            n_jobs=1
        )

        for index, feature in enumerate(X_test.columns):

            importance_results.append({
                "Model": model_name,
                "Feature": feature,
                "Mean Importance": importance.importances_mean[index],
                "Std Importance": importance.importances_std[index]
            })

        model_results = pd.DataFrame([
            row for row in importance_results
            if row["Model"] == model_name
        ])

        model_results = model_results.sort_values(
            by="Mean Importance",
            ascending=False
        )

        print(model_results.to_string(index=False))

    importance_df = pd.DataFrame(importance_results)

    importance_df.to_csv(
        "permutation_importance_results.csv",
        index=False
    )

    pivot_data = importance_df.pivot(
        index="Feature",
        columns="Model",
        values="Mean Importance"
    )

    pivot_data = pivot_data.sort_values(
        by="Random Forest"
    )

    pivot_data.plot(
        kind="barh",
        figsize=(10, 7)
    )

    plt.axvline(x=0, linestyle="--")

    plt.title("Permutation Feature Importance Comparison")
    plt.xlabel("Mean Importance (Balanced Accuracy)")
    plt.ylabel("Features")

    plt.tight_layout()

    plt.savefig(
        "feature_importance_comparison.png",
        dpi=300
    )

    plt.close()

    print("Feature importance graph saved successfully.")
    print("\nPermutation importance results saved successfully.")

# SAVE RESULTS

def save_results(results):
    df = pd.DataFrame(results)

    output_path = "final_model_results.csv"

    df.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")


# MAIN EXECUTION

if __name__ == "__main__":
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("DATASET SPLIT SUCCESSFULLY")
    print("--------------------------")
    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    print("\nSTARTING 5-FOLD CROSS-VALIDATION...")
    perform_cross_validation(X_train, y_train)

    print("\nTRAINING RANDOM FOREST...")

    rf_model = build_random_forest()
    rf_model.fit(X_train, y_train)

    print("\nTRAINING XGBOOST...")

    xgb_model = build_xgboost()
    xgb_model.fit(X_train, y_train)

    models = {
        "Random Forest": rf_model,
        "XGBoost": xgb_model
    }

    print("\nSTARTING GENDER FAIRNESS EVALUATION...")

    evaluate_gender_fairness(
        models,
        X_test,
        y_test
    )

    print("\nSTARTING FEATURE IMPORTANCE EVALUATION...")

    evaluate_feature_importance(
        models,
        X_test,
        y_test
    )

    evaluate_model(
        rf_model,
        X_test,
        y_test,
        "RANDOM FOREST"
    )

    evaluate_model(
        xgb_model,
        X_test,
        y_test,
        "XGBOOST"
    )

    results = []

    for model_name, model in [
        ("Random Forest", rf_model),
        ("XGBoost", xgb_model)
    ]:
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Approved Recall": recall_score(y_test, predictions, pos_label=1, zero_division=0),
            "Rejected Recall": recall_score(y_test, predictions, pos_label=0, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
            "Balanced Accuracy": balanced_accuracy_score(y_test, predictions),
            "ROC-AUC": roc_auc_score(y_test, probabilities)
        })

    save_results(results)

    results_df = pd.DataFrame(results)

    performance_metrics = [
        "Accuracy",
        "Precision",
        "Approved Recall",
        "Rejected Recall",
        "F1 Score",
        "Balanced Accuracy",
        "ROC-AUC"
    ]

    performance_plot = results_df.set_index("Model")[
        performance_metrics
    ]

    performance_plot.T.plot(
        kind="bar",
        figsize=(12, 7)
    )

    plt.title("Random Forest vs XGBoost Performance")
    plt.xlabel("Evaluation Metrics")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=25, ha="right")
    plt.legend(title="Model")

    plt.tight_layout()

    plt.savefig(
        "model_performance_comparison.png",
        dpi=300
    )

    plt.close()

    print("Model performance graph saved successfully.")