import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load the dataset
data = pd.read_csv("dataset/train_u6lujuX_CVtuZ9i.csv")

# Remove Loan_ID because it does not help predict loan approval
data = data.drop("Loan_ID", axis=1)

# Fill missing categorical values with the most common value
categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Self_Employed"
]

for column in categorical_columns:
    data[column] = data[column].fillna(data[column].mode()[0])

# Fill missing numerical values with the median
numerical_columns = [
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

for column in numerical_columns:
    data[column] = data[column].fillna(data[column].median())

# Convert categorical columns into numbers
encoder = LabelEncoder()

for column in categorical_columns + ["Education", "Property_Area"]:
    data[column] = encoder.fit_transform(data[column])

# Convert target variable: Y = 1, N = 0
data["Loan_Status"] = data["Loan_Status"].map({"Y": 1, "N": 0})

# Display the processed data
print("Processed Dataset:")
print(data.head())

print("\nMissing values after preprocessing:")
print(data.isnull().sum())