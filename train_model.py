import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from xgboost import XGBClassifier

# 1. LOAD DATA
data = pd.read_csv("dataset/train_u6lujuX_CVtuZ9i.csv")

# 2. REMOVE ID
data = data.drop("Loan_ID", axis=1)

# 3. HANDLE MISSING VALUES
cat = ["Gender", "Married", "Dependents", "Self_Employed"]
num = ["LoanAmount", "Loan_Amount_Term", "Credit_History"]

for c in cat:
    data[c] = data[c].fillna(data[c].mode()[0])

for c in num:
    data[c] = data[c].fillna(data[c].median())

# 4. FEATURE ENGINEERING
data["TotalIncome"] = data["ApplicantIncome"] + data["CoapplicantIncome"]
data["LoanToIncomeRatio"] = data["LoanAmount"] / (data["TotalIncome"] + 1)
data["IncomePerDependent"] = data["TotalIncome"] / (
    data["Dependents"].replace("3+", "3").astype(int) + 1
)
data["LoanBurdenCategory"] = pd.cut(
    data["LoanToIncomeRatio"],
    bins=[-1, 0.2, 0.4, 0.6, 10],
    labels=[0, 1, 2, 3]
).astype(int)

# 5. ENCODE
columns = cat + ["Education", "Property_Area"]

encoders = {}

for c in columns:
    encoders[c] = LabelEncoder()
    data[c] = encoders[c].fit_transform(data[c])

# 6. TARGET
data["Loan_Status"] = data["Loan_Status"].map({"Y": 1, "N": 0})

X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

# 7. SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 8. RANDOM FOREST
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    random_state=42
)

# 9. XGBOOST
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)

# 10. ENSEMBLE
ensemble = VotingClassifier(
    estimators=[("rf", rf), ("xgb", xgb)],
    voting="soft"
)

# 11. TRAIN
rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)
ensemble.fit(X_train, y_train)

# 12. PREDICTIONS
models = {
    "Random Forest": rf,
    "XGBoost": xgb,
    "Soft Voting": ensemble
}

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

for name, model in models.items():
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    print(f"\n{name}")
    print(f"Accuracy: {accuracy_score(y_test, pred) * 100:.2f}%")
    print(f"ROC-AUC: {roc_auc_score(y_test, prob):.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    ensemble.predict(X_test),
    target_names=["Rejected", "Approved"]
))