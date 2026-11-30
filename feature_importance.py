import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("dataset/train_u6lujuX_CVtuZ9i.csv")
data = data.drop(columns=["Loan_ID"], errors="ignore")
data = data.dropna(subset=["Loan_Status"])

X = data.drop(columns=["Loan_Status"]).copy()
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

preprocessor = ColumnTransformer([
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical),

    ("numerical", SimpleImputer(strategy="median"), numerical)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

model.fit(X_train, y_train)

feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance = model.named_steps[
    "classifier"
].feature_importances_

results = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Map encoded features to their correct original feature names
def get_original_feature(name):
    name = name.split("__", 1)[-1]

    for feature in categorical + numerical:
        if name == feature or name.startswith(feature + "_"):
            return feature

    return name

results["Original_Feature"] = results["Feature"].apply(
    get_original_feature
)

summary = (
    results.groupby("Original_Feature")["Importance"]
    .sum()
    .sort_values(ascending=False)
)

print("\nFeature Importance Ranking:")
print(summary.round(4).to_string())

summary.to_csv("feature_importance_results.csv", header=["Importance"])

summary.sort_values().plot(kind="barh", figsize=(9, 6))
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

print("\nSaved feature_importance_results.csv")
print("Saved feature_importance.png")