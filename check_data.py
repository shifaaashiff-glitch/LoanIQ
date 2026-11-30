import pandas as pd

data = pd.read_csv("dataset/train_u6lujuX_CVtuZ9i.csv")

print("First 5 rows:")
print(data.head())

print("\nColumns:")
print(data.columns.tolist())

print("\nDataset shape:")
print(data.shape)

print("\nMissing values:")
print(data.isnull().sum())