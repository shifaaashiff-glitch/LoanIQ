import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score

DATA_PATH = "dataset/train_u6lujuX_CVtuZ9i.csv"
RANDOM_STATE = 42


def main():
    data = pd.read_csv(DATA_PATH)
    data = data.drop(columns=["Loan_ID"], errors="ignore")
    data = data.dropna(subset=["Loan_Status"])

    X = data.drop(columns=["Loan_Status"])
    y = data["Loan_Status"].map({"N": 0, "Y": 1})

    X["Dependents"] = X["Dependents"].replace("3+", "3")

    categorical = [
        "Gender", "Married", "Dependents",
        "Education", "Self_Employed", "Property_Area"
    ]

    numerical = [
        "ApplicantIncome", "CoapplicantIncome",
        "LoanAmount", "Loan_Amount_Term", "Credit_History"
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    def build_model(weight_credit_history=False):
        preprocessor = ColumnTransformer([
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical),

            ("numerical", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numerical)
        ])

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=2000))
        ])

        return model

    # Model 1: Ordinary Logistic Regression
    baseline = build_model()
    baseline.fit(X_train, y_train)

    baseline_probs = baseline.predict_proba(X_test)[:, 1]
    baseline_preds = (baseline_probs >= 0.5).astype(int)

    # Model 2: Explicitly increase Credit_History's influence
    weighted = build_model()
    weighted.fit(X_train, y_train)

    feature_names = weighted.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    classifier = weighted.named_steps["classifier"]

    credit_index = next(
        i for i, name in enumerate(feature_names)
        if name.endswith("__Credit_History")
    )

    # Increase the learned Credit_History coefficient by 50%.
    # This is an experimental intervention, not a learned optimum.
    classifier.coef_[0, credit_index] *= 1.5

    weighted_probs = weighted.predict_proba(X_test)[:, 1]
    weighted_preds = (weighted_probs >= 0.5).astype(int)

    results = pd.DataFrame([
        {
            "Experiment": "Ordinary Logistic Regression",
            "Accuracy": round(
                accuracy_score(y_test, baseline_preds) * 100, 2
            ),
            "ROC_AUC": round(
                roc_auc_score(y_test, baseline_probs), 4
            ),
            "Rejected_Recall": round(
                recall_score(y_test, baseline_preds, pos_label=0) * 100,
                2
            )
        },
        {
            "Experiment": "Credit History Weight x1.5",
            "Accuracy": round(
                accuracy_score(y_test, weighted_preds) * 100, 2
            ),
            "ROC_AUC": round(
                roc_auc_score(y_test, weighted_probs), 4
            ),
            "Rejected_Recall": round(
                recall_score(y_test, weighted_preds, pos_label=0) * 100,
                2
            )
        }
    ])

    print("\nFeature Weighting Comparison:")
    print(results.to_string(index=False))

    results.to_csv("feature_weighting_results.csv", index=False)
    print("\nSaved to feature_weighting_results.csv")


if __name__ == "__main__":
    main()