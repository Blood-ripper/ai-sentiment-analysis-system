import re
import joblib
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Customer Review Sentiment Analyzer",
    page_icon="💬",
    layout="centered"
)

@st.cache_resource
def load_pipeline():
    return joblib.load("models/sentiment_pipeline.pkl")

def clean_input(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.strip()

st.title("💬 Customer Review Sentiment Analysis")
st.write(
    "Enter any customer review below to automatically classify its sentiment as "
    "**Positive**, **Negative**, or **Neutral**, along with the model's confidence score."
)

try:
    pipeline = load_pipeline()
except FileNotFoundError:
    st.error("Model file `models/sentiment_pipeline.pkl` not found. Please run the notebook first.")
    st.stop()

if "review_text" not in st.session_state:
    st.session_state.review_text = ""

st.caption("Quickly test with a sample review:")
col1, col2, col3 = st.columns(3)
if col1.button("😊 Positive Sample"):
    st.session_state.review_text = "I really like this product; it is useful, reliable, and easy to use. Overall, I am satisfied with the experience."
if col2.button("😐 Neutral Sample"):
    st.session_state.review_text = "The package contains the item, a cable, and a user manual. I am still evaluating the product."
if col3.button("😞 Negative Sample"):
    st.session_state.review_text = "The product stopped working after only a few days. I would not recommend it based on my experience."

review_input = st.text_area(
    "Enter Customer Review Text:",
    value=st.session_state.review_text,
    height=130,
    placeholder="e.g., The battery lasts a long time and charges quickly. I would consider buying it again."
)

if st.button("Analyze Sentiment", type="primary"):
    if not review_input.strip():
        st.warning("Please enter a review before clicking Analyze.")
    else:
        cleaned_review = clean_input(review_input)
        prediction = pipeline.predict([cleaned_review])[0]
        probabilities = pipeline.predict_proba([cleaned_review])[0]
        classes = pipeline.classes_
        confidence = max(probabilities) * 100

        st.subheader("Analysis Result")
        if prediction == "Positive":
            st.success(f"**Predicted Sentiment:** Positive 😊  |  **Confidence:** {confidence:.2f}%")
        elif prediction == "Negative":
            st.error(f"**Predicted Sentiment:** Negative 😞  |  **Confidence:** {confidence:.2f}%")
        else:
            st.info(f"**Predicted Sentiment:** Neutral 😐  |  **Confidence:** {confidence:.2f}%")

        st.markdown("#### Class Probability Breakdown")
        prob_df = pd.DataFrame({
            "Sentiment Class": classes,
            "Probability (%)": [round(p * 100, 2) for p in probabilities]
        }).set_index("Sentiment Class")
        st.bar_chart(prob_df)
        st.table(prob_df)
