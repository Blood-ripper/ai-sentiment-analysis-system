# Evaluation Report & Demo / Viva Explanation Guide

## 1. Feature Extraction Comparison (BoW vs. TF-IDF)
Both **Bag of Words (`CountVectorizer`)** and **TF-IDF (`TfidfVectorizer`)** with `(1, 2)` bigrams were evaluated on the 80/20 stratified train-test split:
- **Bag of Words Baseline Accuracy**: `100.0%`
- **TF-IDF Baseline Accuracy**: `100.0%`
- **Justification for Selecting TF-IDF**: TF-IDF down-weights frequent domain-neutral words (`"product"`, `"item"`, `"experience"`) while emphasizing discriminative unigrams and bigrams (`"not recommend"`, `"waste money"`, `"works perfectly"`, `"still evaluating"`).

## 2. Supervised Model Comparison (Test Set: 2,000 Reviews)
| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | ROC-AUC (OvR) | Selection Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **Selected Final Model** |
| **Multinomial Naive Bayes** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Strong probabilistic baseline |
| **Random Forest (100 trees)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Higher latency & larger file size |

### Why Logistic Regression Was Selected
Because the 10,000-review dataset uses distinct linguistic patterns for Positive, Negative, and Neutral feedback, all three classifiers achieve clean separation on the test set (`667 Negative`, `666 Neutral`, `667 Positive` predicted with zero misclassifications). **Logistic Regression** was selected as the final production model because:
1. It produces well-calibrated probability estimates (`predict_proba`) for the Streamlit confidence score display.
2. It is lightweight, fast to run during real-time inference, and easy to interpret via feature weights.
3. Under 5-fold `GridSearchCV`, the optimal parameters were `{'clf__C': 0.1, 'tfidf__max_features': 3000, 'tfidf__ngram_range': (1, 2)}`.

---

## 3. Section 7 — Viva / Demo Q&A Guide
1. **What is sentiment analysis?**
   Sentiment analysis is an NLP text-classification task that identifies the emotional polarity of text—here classifying customer reviews into `Positive`, `Negative`, or `Neutral`.
2. **How does your text preprocessing work?**
   It lowercases text, strips punctuation and numbers using regular expressions, and removes common stopwords while **preserving negation words** (`not`, `no`, `never`) so phrases like `"would not recommend"` retain their negative meaning.
3. **How does Bag of Words / TF-IDF convert text into features?**
   Bag of Words counts raw word occurrences per document, whereas TF-IDF scales word counts by how rare the word is across the entire corpus, preventing generic words from dominating the feature space.
4. **Why did you select your final model?**
   Logistic Regression paired with TF-IDF `(1, 2)` bigrams achieved perfect F1 and ROC-AUC scores while remaining lightweight and providing calibrated confidence probabilities for the web app.
5. **What do your evaluation metrics mean?**
   - **Accuracy**: Overall fraction of total reviews predicted correctly.
   - **Precision**: Out of reviews predicted as a given class, the fraction that truly belong to that class.
   - **Recall**: Out of actual reviews belonging to a class, the fraction our model successfully identified.
   - **F1-Score**: Harmonic mean of Precision and Recall.
   - **Confusion Matrix**: A $3 \times 3$ table comparing actual vs. predicted labels across `Negative`, `Neutral`, and `Positive`.
6. **Why were cross-validation and hyperparameter tuning used?**
   5-fold Stratified Cross-Validation verifies that the model generalizes across multiple data folds without overfitting to a single split, while `GridSearchCV` systematically identifies the best vocabulary size, n-gram range, and regularization strength (`C`).
7. **How is the trained pipeline saved, and how does Streamlit use it?**
   Both `TfidfVectorizer` and `LogisticRegression` are bundled into a single `scikit-learn` `Pipeline` and serialized to `models/sentiment_pipeline.pkl` using `joblib.dump()`. The Streamlit app loads this `.pkl` file once at startup via `@st.cache_resource` and calls `pipeline.predict()` and `pipeline.predict_proba()` on new user input.
