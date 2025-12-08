
## Disease Analyzer 🩺🤖

An intelligent disease prediction system powered by machine learning. NurseAI predicts possible diseases based on symptoms using trained classification models and provides insights like symptoms distribution, feature occurrence, ensemble performance, and dataset analysis.

## 🚀 Project Overview

disease analyzer is an end–to–end ML-driven disease prediction web application designed to analyze symptoms and identify likely diseases. The app integrates multiple trained models for reliable prediction and comparative evaluation. The project emphasizes data-driven feature encoding, extensive preprocessing, and statistical analysis of large synthetic and aggregated medical datasets.

## 📊 Dataset & Preprocessing

A large medical dataset with 50,000 records was built using structured symptom–disease mappings and augmentation. Techniques include symptom one-hot encoding, label encoding, noise reduction & normalization, balanced feature weights, and cross-validation.

## 🧠 Models Used

Decision Tree, Random Forest, KNN, Naive Bayes, SVM, and Ensemble Voting (hard voting). Ensemble improves decision stability and handles unseen combinations effectively.

## 📈 Model Evaluation

Metrics per model: accuracy, precision, recall, F1. Visuals include performance comparison, cross-validation, symptom distribution, and disease frequency.

## 🧭 System Flow

User selects symptoms → input vector encoding → model prediction → label decoding → display results → insights.

## 🔍 Anomalies & Fixes

- Label mismatch fixed using inverse encoding.
- Mixed input types resolved using numeric label enforcement.
- Empty vector prediction handled.

## 🌱 Improvement Scope

- Symptom severity scale
- Treatment recommendation
- XAI integration
- Real dataset integration

## 💻 Installation

```
git clone <repo>
cd app
pip install -r requirements.txt
python app.py
```

## ▶️ Usage

Open http://localhost:5000 and select symptoms, model, and view prediction + metrics.

## 👨‍⚕️ Conclusion

Disease analyzer is a scalable ML-based disease analyzer demonstrating advanced preprocessing, model evaluation, and ensemble learning. Suitable for clinical dataset integration and real-world AI health systems.
