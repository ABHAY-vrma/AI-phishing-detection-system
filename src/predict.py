import joblib
import pandas as pd
from scipy.sparse import hstack

from features import extract_features

MODEL_PATH = "../models/phishing_nlp_model.pkl"
WORD_VECTORIZER_PATH = "../models/word_tfidf_vectorizer.pkl"
CHAR_VECTORIZER_PATH = "../models/char_tfidf_vectorizer.pkl"

model = joblib.load(MODEL_PATH)
word_vectorizer = joblib.load(WORD_VECTORIZER_PATH)
char_vectorizer = joblib.load(CHAR_VECTORIZER_PATH)


def predict_url(url: str):
    structural = pd.DataFrame([extract_features(url)])

    word_features = word_vectorizer.transform([url])
    char_features = char_vectorizer.transform([url])

    X = hstack([
        structural.values,
        word_features,
        char_features
    ])

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]

    phishing_probability = probabilities[0]
    legitimate_probability = probabilities[1]

    if prediction == 0:
        result = "Phishing"
        raw_confidence = phishing_probability * 100
    else:
        result = "Legitimate"
        raw_confidence = legitimate_probability * 100

    # Prevent unrealistic 100% confidence in real-world demo
    confidence = min(raw_confidence, 97.5)

    return {
        "url": url,
        "prediction": result,
        "confidence": round(confidence, 2),
        "phishing_probability": round(phishing_probability * 100, 2),
        "legitimate_probability": round(legitimate_probability * 100, 2),
        "features": extract_features(url)
    }


def get_risk_indicators(result):
    indicators = []
    features = result["features"]

    if features["has_suspicious_word"]:
        indicators.append({
            "level": "High",
            "text": "URL contains suspicious keyword such as login, verify, secure, account or update."
        })

    if features["has_brand_word"]:
        indicators.append({
            "level": "Medium",
            "text": "URL contains a popular brand-related word. Verify the official domain carefully."
        })

    if features["num_subdomains"] >= 2:
        indicators.append({
            "level": "Medium",
            "text": f"URL contains {features['num_subdomains']} extra subdomains."
        })

    if features["url_length"] > 75:
        indicators.append({
            "level": "Medium",
            "text": "URL length is unusually high."
        })

    if features["has_at_symbol"]:
        indicators.append({
            "level": "High",
            "text": "URL contains @ symbol, which can hide the actual destination."
        })

    if features["has_ip_address"]:
        indicators.append({
            "level": "Information",
            "text": "The domain is an IP address. IP-based portals can be legitimate, such as internal college or organization portals."
        })

    if not features["has_https"]:
        indicators.append({
            "level": "Information",
            "text": "URL does not use HTTPS. Do not enter sensitive information unless you trust the website."
        })

    if features["has_suspicious_tld"]:
        indicators.append({
            "level": "High",
            "text": "URL uses a top-level domain commonly associated with suspicious websites."
        })

    if features["num_special_chars"] > 10:
        indicators.append({
            "level": "Medium",
            "text": "URL contains a high number of special characters."
        })

    if not indicators:
        indicators.append({
            "level": "Low",
            "text": "No major suspicious URL pattern was detected."
        })

    return indicators