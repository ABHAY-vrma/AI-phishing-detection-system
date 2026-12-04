import streamlit as st
import pandas as pd

from predict import predict_url, get_risk_indicators

st.set_page_config(
    page_title="AI Phishing URL Detector",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ AI-Based Phishing URL Detection System")
st.caption("Handmade with LOve by ABHAY VERMA")

tab1, tab2, tab3 = st.tabs(
    ["🔍 URL Checker", "📊 Model Results", "🧠 NLP Information"]
)

with tab1:
    st.markdown(
        "Enter a URL below. The system uses Machine Learning and NLP-based "
        "TF-IDF features to classify it as **Phishing** or **Legitimate**."
    )

    url = st.text_input(
        "Enter URL",
        placeholder="https://example.com/login",
        help="Paste the complete URL you want to check"
    )

    if st.button("Check URL"):
        if not url.strip():
            st.error("Please enter a URL first.")
        else:
            with st.spinner("Analyzing URL using ML and NLP features..."):
                result = predict_url(url)

            if result["prediction"] == "Phishing":
                st.error(
                    f"⚠️ Prediction: Phishing URL\n\n"
                    f"Confidence: {result['confidence']}%"
                )
            else:
                st.success(
                    f"✅ Prediction: Legitimate URL\n\n"
                    f"Confidence: {result['confidence']}%"
                )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Phishing Probability",
                    f"{result['phishing_probability']}%"
                )

            with col2:
                st.metric(
                    "Legitimate Probability",
                    f"{result['legitimate_probability']}%"
                )

            st.subheader("Risk Score")

            phishing_risk = result["phishing_probability"] / 100
            st.progress(
                 phishing_risk,
                 text=f"Phishing Risk: {result['phishing_probability']}%"
            )

            legitimate_risk = result["legitimate_probability"] / 100
            st.progress(
                legitimate_risk,
                text=f"Legitimate Probability: {result['legitimate_probability']}%"
            )
                                

            st.subheader("Risk Indicators")
            st.info(
                "These indicators explain patterns found in the URL. "
                "They are not individual final decisions."
            )

            for indicator in get_risk_indicators(result):
                if indicator["level"] == "High":
                    st.error(f"**High risk:** {indicator['text']}")
                elif indicator["level"] == "Medium":
                    st.warning(f"**Medium risk:** {indicator['text']}")
                elif indicator["level"] == "Information":
                    st.info(f"**Information:** {indicator['text']}")
                else:
                    st.success(f"**Low risk:** {indicator['text']}")

            st.subheader("Extracted URL Features")
            features_df = pd.DataFrame(
                list(result["features"].items()),
                columns=["Feature", "Value"]
            )
            st.dataframe(features_df, use_container_width=True)

with tab2:
    st.subheader("Model Performance")

    results_data = {
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "Logistic Regression + NLP",
            "Random Forest + NLP"
        ],
        "Accuracy": [
            "99.22%",
            "99.35%",
            "99.65%",
            "99.825%"
        ],
        "Precision": [
            "98.75%",
            "99.09%",
            "99.44%",
            "99.695%"
        ],
        "Recall": [
            "99.91%",
            "99.78%",
            "99.96%",
            "100%"
        ],
        "F1 Score": [
            "99.33%",
            "99.43%",
            "99.70%",
            "99.8475%"
        ]
    }

    results_df = pd.DataFrame(results_data)
    st.dataframe(results_df, use_container_width=True)

    st.success(
        "Random Forest with NLP features achieved the best performance "
        "and is used for final URL prediction."
    )

with tab3:
    st.subheader("How NLP is used")

    st.markdown(
        """
        The system uses **Natural Language Processing (NLP)** to analyze the text 
        pattern of a URL. Along with structural features, the model learns from 
        textual patterns present in legitimate and phishing URLs.

        ### NLP Techniques Used

        - **TF-IDF Word N-grams:** Detects meaningful word combinations such as  
          `secure login`, `verify account`, and `paypal login`.

        - **TF-IDF Character N-grams:** Detects suspicious character patterns such as  
          `paypa1`, `secure-login`, and unusual domain text.

        - **N-gram Analysis:** The model studies one-word and two-word sequences  
          from URLs.

        ### Why NLP is Important

        Phishing URLs often contain misleading words, copied brand names, urgent 
        action words, and unusual character combinations. TF-IDF converts these 
        text patterns into numerical features that the machine-learning model can 
        learn from.

        ### Final Architecture

        `URL → Structural Features + TF-IDF NLP Features → Random Forest → Prediction`
        """
    )

st.markdown("---")
st.markdown(
    "**Handmade with LOVE by ABHAY VERMA**"
)