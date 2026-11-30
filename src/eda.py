import pandas as pd

df = pd.read_csv("data/paysim_raw.csv")

print("--- Dataset Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

print("--- Missing Values ---")
print(df.isnull().sum(), "\n")

print("--- Fraud vs Normal Count ---")
print(df["isFraud"].value_counts())
print(f"Fraud Percentage: {df['isFraud'].mean() * 100:.4f}%\n")

print("--- Fraud by Transaction Type ---")
print(df.groupby("type")["isFraud"].agg(["count", "sum", "mean"]))

# App eke quick testing walata podi sample ekak save kirima
sample_df = df.sample(n=2000, random_state=42)
sample_df.to_csv("data/sample_transactions.csv", index=False)
print("\nSaved 2,000 rows to data/sample_transactions.csv!")