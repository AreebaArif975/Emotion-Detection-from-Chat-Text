# 🧠 Emotion Detection from Chat Text

An end-to-end NLP pipeline that classifies emotions from raw chat text using classical machine learning — built, compared, and debugged from scratch.

---

## 📌 Overview

This project tackles multi-class text classification: given a sentence like *"I'm feeling really low today"*, predict the emotion — `sadness`, `joy`, `anger`, `fear`, `love`, or `surprise`. The full ML workflow is implemented from data loading and preprocessing through vectorization, model training, comparison, and evaluation.

---

## 👤 Project Type

**Individual Project**

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Scikit-learn | ML models, vectorizers, pipelines, metrics |
| Pandas | Data handling |
| NumPy | Numerical operations |

---

## 📦 Dataset

Three-split labeled dataset:

| File | Purpose |
|------|---------|
| `train.txt` | Model training |
| `val.txt` | Model comparison and tuning |
| `test.txt` | Final unbiased evaluation |

Format per line: `text ; emotion`

Example:
```
im feeling rather rotten so im not very ambitious right now;sadness
```

---

## ✨ Features

- ✅ Full ML pipeline: data loading → preprocessing → vectorization → training → evaluation
- ✅ Multiple vectorization strategies (CountVectorizer, TF-IDF, N-Grams)
- ✅ Model comparison: Naive Bayes vs Logistic Regression
- ✅ Scikit-learn Pipelines to prevent data leakage
- ✅ F1-score based evaluation to handle class imbalance
- ✅ Custom sentence testing for model debugging and negation handling analysis

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install scikit-learn pandas numpy
```

### Run

```bash
python emotion_detection.py
```

---

## 🧪 Models & Experiments

| Vectorizer | Model | Notes |
|------------|-------|-------|
| CountVectorizer | Naive Bayes | Strong baseline |
| TF-IDF | Naive Bayes | Slightly weaker |
| TF-IDF | Logistic Regression | Best overall F1 |
| TF-IDF + N-Grams (1,2) | Logistic Regression | Better context, marginal F1 drop |

> Key insight: more complex features don't always mean better scores — a core lesson in real ML.

---

## 📊 Evaluation

Metrics used:
- **Precision** — When the model predicts an emotion, how often is it correct?
- **Recall** — Out of all actual emotions, how many did the model catch?
- **F1-Score** — Harmonic mean of precision and recall; primary metric due to class imbalance

---

## 🧠 Concepts Covered

- Multi-class text classification
- NLP preprocessing and feature engineering
- Bag-of-Words, TF-IDF, N-Gram modeling
- Naive Bayes and Logistic Regression
- Scikit-learn Pipeline design
- Class imbalance and metric selection
- Model debugging and sanity testing
