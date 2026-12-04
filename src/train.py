import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

from features import extract_features, get_feature_names

CSV_PATH = "../data/PhiUSIIL_Phishing_URL_Dataset (1).csv"
MODEL_PATH = "../models/phishing_model.pkl"

print("Loading dataset...")
df = pd.read_csv(CSV_PATH)

print("Original rows:", len(df))

# Remove duplicate URLs and empty values
df = df.drop_duplicates(subset=["URL"]).dropna(subset=["URL", "label"])
print("Rows after cleaning:", len(df))

# Use a manageable sample for fast first training
# You can increase it later after confirming everything works
df = df.sample(n=20000, random_state=42).reset_index(drop=True)
print("Rows used for training:", len(df))

print("Extracting features...")
feature_rows = []

for url in df["URL"]:
    feature_rows.append(extract_features(url))

X = pd.DataFrame(feature_rows)
y = df["label"].astype(int)

print("Features created:", X.shape)
print("Class distribution:")
print(y.value_counts())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"../reports/confusion_matrix_{name.replace(' ', '_').lower()}.png")
    plt.close()

results_df = pd.DataFrame(results)
print("\nModel Comparison:")
print(results_df)

results_df.to_csv("../reports/model_results.csv", index=False)

# Save best model: Random Forest
best_model = models["Random Forest"]
joblib.dump(best_model, MODEL_PATH)
print(f"\nModel saved at: {MODEL_PATH}")

# Feature importance
importances = best_model.feature_importances_
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Important Features:")
print(importance_df.head(10))

plt.figure(figsize=(8, 5))
sns.barplot(
    data=importance_df.head(10),
    x="Importance",
    y="Feature"
)
plt.title("Top 10 Feature Importances")
plt.tight_layout()
plt.savefig("../reports/feature_importance.png")
plt.close()

print("\nTraining completed successfully")