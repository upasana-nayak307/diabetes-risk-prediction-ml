# 🏥 Diabetes Risk Assessment System

AI-Based Early Screening Tool using Machine Learning

## 📌 Project Overview

This project is a Machine Learning-based Diabetes Risk Assessment System built using LightGBM.  
The model predicts the probability of diabetes based on patient health indicators and provides explainable insights using SHAP.

The goal is to support early risk detection and assist in preventive healthcare decisions.

---

## 🚀 Features

- Binary Classification (Diabetes / No Diabetes)
- LightGBM Model for high performance
- Feature Engineering (BMI_Age, BP_Chol, Lifestyle_Risk)
- Model Evaluation (Accuracy, Precision, Recall, F1, ROC-AUC)
- Confusion Matrix
- ROC Curve
- Feature Importance Graph
- SHAP Explainability
- Streamlit UI for user interaction

---

## 📊 Model Performance

| Metric       | Score |
|--------------|-------|
| Accuracy     | 86%   |
| ROC-AUC      | 0.90+ |
| Precision    | High  |
| Recall       |Strong |

---

## 📁 Project Structure
diabetes_Project/
│
├── data/
│   └── diabetes.csv
│
├── model/
│   ├── diabetes_model.pkl
│   └── model_columns.pkl
│
├── images/
│   ├── confusion_matrix.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── roc_curve.png
│   └── shap_summary.png
│
├── train.py
├── app.py
└── Readme.md


## ⚙️ Tech Stack

- Python
- LightGBM
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- SHAP
- Streamlit


## 🧠 Feature Engineering

The following engineered features were added:

- `BMI_Age` → BMI × Age
- `BP_Chol` → HighBP × HighChol
- `Lifestyle_Risk` → Smoker + Physical Activity + Alcohol Consumption

These improved predictive performance.


## 📈 Explainability

SHAP (SHapley Additive exPlanations) is used to interpret model predictions and understand global feature impact.

Key Insights:
- BMI_Age is a strong predictor
- High Blood Pressure significantly increases risk
- Lifestyle factors influence probability

---

## 📸 Screenshots

### 🧠 Feature Importance
![Feature Importance](images/feature_importance.png)

### 📊 Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

### 📈 ROC Curve
![ROC Curve](images/roc_curve.png)

### 🔍 SHAP Summary
![SHAP Summary](images/shap_summary.png)

All evaluation graphs and outputs are attached as screenshots as per submission guidelines.

---

## 🖥️ How to Run the Project

### 1️⃣ Install dependencies

pip install -r requirements.txt

### 2️⃣ Train the model

python train.py

### 3️⃣ Run Streamlit App

streamlit run app.py


---

## 🎯 Use Case

- Early screening support tool
- Healthcare data analysis
- Preventive health awareness
- Academic Machine Learning project

---

## 👩‍💻 Author

Upasana Nayak  
B.Tech – Data Science  
Microsoft Elevate Internship Project