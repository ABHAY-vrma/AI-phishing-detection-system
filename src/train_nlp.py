import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from scipy.sparse import hstack

from features import extract_features

CSV_PATH = "../data/PhiUSIIL_Phishing_URL_Dataset (1).csv"
MODEL_PATH = "../models/phishing_nlp_model.pkl"
VECTORIZER_PATH = "../models/tfidf_vectorizer.pkl"

print("Loading dataset...")
df = pd.read_csv(CSV_PATH)

df = df.drop_duplicates(subset=["URL"]).dropna(subset=["URL", "label"])
df = df.sample(n=20000, random_state=42).reset_index(drop=True)

print("Rows used:", len(df))
print("Class distribution:")
print(df["label"].value_counts())

print("\nExtracting structural features...")
structural_features = pd.DataFrame(
    [extract_features(url) for url in df["URL"]]
)

print("Creating NLP features...")

# Word-level TF-IDF
word_vectorizer = TfidfVectorizer(
    lowercase=True,
    analyzer="word",
    token_pattern=r"[A-Za-z0-9]+",
    ngram_range=(1, 2),
    max_features=3000
)

word_features = word_vectorizer.fit_transform(df["URL"])

# Character-level TF-IDF
char_vectorizer = TfidfVectorizer(
    lowercase=True,
    analyzer="char_wb",
    ngram_range=(3, 5),
    max_features=5000
)

char_features = char_vectorizer.fit_transform(df["URL"])

# Combine structural + NLP features
X = hstack([
    structural_features.values,
    word_features,
    char_features
])

y = df["label"].astype(int)

print("Final feature matrix shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

models = {
    "Logistic Regression NLP": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    "Random Forest NLP": RandomForestClassifier(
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
print("\nNLP Model Comparison:")
print(results_df)

results_df.to_csv("../reports/nlp_model_results.csv", index=False)

# Save Random Forest NLP model and vectorizers
best_model = models["Random Forest NLP"]
joblib.dump(best_model, MODEL_PATH)
joblib.dump(word_vectorizer, VECTORIZER_PATH.replace("tfidf_vectorizer", "word_tfidf_vectorizer"))
joblib.dump(char_vectorizer, VECTORIZER_PATH.replace("tfidf_vectorizer", "char_tfidf_vectorizer"))

print("\nNLP model saved successfully")
print("Model:", MODEL_PATH)
print("Word vectorizer: ../models/word_tfidf_vectorizer.pkl")
print("Character vectorizer: ../models/char_tfidf_vectorizer.pkl")