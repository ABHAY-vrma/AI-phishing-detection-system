import pandas as pd

csv_path = "../data/PhiUSIIL_Phishing_URL_Dataset (1).csv"

df = pd.read_csv(csv_path)

print("Dataset loaded successfully")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("\nFirst 5 columns:")
print(df.columns[:5].tolist())

print("\nURL column exists:", "URL" in df.columns)
print("Label column exists:", "label" in df.columns)

print("\nLabel counts:")
print(df["label"].value_counts())

print("\nSample URL:")
print(df["URL"].iloc[0])