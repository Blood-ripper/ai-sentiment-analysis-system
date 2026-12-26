# AI-Powered Customer Review Sentiment Analysis System

## 1. Project Overview
Manually reading and classifying thousands of customer reviews is slow and difficult to scale. This project builds an end-to-end Natural Language Processing (NLP) and Machine Learning system that automatically classifies customer review text into **Positive**, **Negative**, or **Neutral** sentiment and serves real-time predictions with confidence scores through a **Streamlit** web application.

## 2. Project Structure
```text
sentiment-analysis/
├── data/
│   └── reviews.csv                  # Full 10,000 customer reviews dataset
├── notebooks/
│   └── sentiment_analysis.ipynb     # End-to-end data cleaning, EDA, preprocessing, training & tuning
├── models/
│   └── sentiment_pipeline.pkl       # Pre-trained & tuned scikit-learn Pipeline (TF-IDF + Logistic Regression)
├── assets/                          # Saved EDA visualizations and Confusion Matrix plots
├── app.py                           # Streamlit web application
├── requirements.txt                 # Required Python dependencies
├── EVALUATION_REPORT.md             # Model comparison, metrics, and Viva/Demo guide
└── README.md                        # Project overview and setup instructions
```

## 3. Dataset Summary
The dataset (`data/reviews.csv`) contains **10,000 customer reviews** across 5 columns:
- `review_id`: Unique identifier for each review (`1` to `10000`)
- `review_text`: Text of the customer review (primary model input)
- `sentiment`: Target class — balanced across `Positive` (3,334), `Negative` (3,333), and `Neutral` (3,333)
- `category`: Product category (`Travel`, `Clothing`, `Sports`, `Beauty`, `Home & Kitchen`, `Electronics`, `Food & Grocery`, `Books`)
- `source`: Feedback channel (`Online Store`, `Customer Survey`, `Website`, `Mobile App`)

## 4. Workflow Summary
1. **Data Cleaning**: Loaded via Pandas, verified zero missing records, and normalized whitespace across all columns.
2. **Exploratory Data Analysis (EDA)**: Analyzed class balance, category-wise sentiment distribution, and word count distributions (saved in `assets/`).
3. **Text Preprocessing**: Converted text to lowercase, stripped punctuation/digits, and removed standard English stopwords while **preserving negation words** (`not`, `no`, `never`, etc.) so negative phrases keep their true polarity.
4. **Feature Extraction**: Compared Bag-of-Words (`CountVectorizer`) and `TfidfVectorizer` with `(1, 2)` bigrams.
5. **Model Training & Tuning**: Compared Multinomial Naive Bayes, Logistic Regression, and Random Forest; tuned the pipeline using 5-fold Stratified Cross-Validation (`GridSearchCV`) and serialized the final pipeline with `joblib`.

## 5. Setup & Execution Instructions
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the Streamlit web application
streamlit run app.py
```
