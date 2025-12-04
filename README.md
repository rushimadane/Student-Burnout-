# 🎓 **Student Burnout Prediction System**

*A Machine Learning–powered Streamlit App for Predicting Student Burnout Levels*

---

## 🚀 **Overview**

The **Student Burnout Prediction System** is an interactive Streamlit application that analyzes academic, lifestyle, and psychological factors to predict a student's burnout level as:

* **Low**
* **Moderate**
* **High**

The system uses **multiple machine learning models** to learn from real survey data:

* 🌲 Random Forest
* 🔥 Gradient Boosting
* 🧠 Support Vector Machine (SVM)
* ➕ Logistic Regression

The app automatically trains all models and selects the **best-performing model (by weighted F1-Score)**.
However, **you can manually switch models** during prediction for comparison.

---

## 🎯 **Key Features**

### 🔍 **Burnout Prediction**

* Predict burnout based on live user inputs.
* Get per-class probability distribution.
* Personalized recommendations based on burnout level.
* Option to choose which ML model to predict with.

### 📈 **Model Insights Dashboard**

* Compare **Accuracy, Weighted F1, Macro F1, Cross-Validation scores, ROC-AUC**.
* View:

  * Confusion Matrix
  * Full Classification Report
  * Top Feature Importances
  * Feature Correlations with Burnout

### 🧮 **Advanced Feature Engineering**

Automatically generates additional useful features like:

* Sleep Efficiency
* Study Intensity
* Wellness Score
* Stress Score

### ⚖️ **Balanced Model Training**

Oversampling ensures balanced representation of:

* High Burnout
* Moderate Burnout
* Low Burnout

---

## 🧠 **Machine Learning Pipeline**

### 1️⃣ Data Cleaning

* Lowercase, sanitized column names
* Missing values imputed with **median**

### 2️⃣ Feature Encoding

* Categorical → numeric
* Attendance bands and exam week mapped
* Label Encoding for burnout categories

### 3️⃣ Feature Scaling

* Models like SVM & Logistic Regression get scaled features
* Tree models use raw features

### 4️⃣ Model Training

Each model gets:

* Train/Test splitter
* 5-fold cross validation
* Full evaluation metrics

### 5️⃣ Best Model Selection

Selected based on:

> **Weighted F1-Score**

Default model for predictions = **Gradient Boosting**

---

## 📊 **Metrics Displayed**

For every model:

| Metric                | Description                            |
| --------------------- | -------------------------------------- |
| Accuracy              | Overall correctness                    |
| F1-Score (Weighted)   | Best metric for imbalanced data        |
| F1-Score (Macro)      | Equal weight for each class            |
| ROC-AUC (OVO)         | Multi-class AUC score                  |
| CV Mean               | Cross-validation mean accuracy         |
| CV Std                | Model stability measure                |
| Confusion Matrix      | Classwise breakdown                    |
| Classification Report | Precision / Recall / F1 for each class |

---

## 🧩 **App Structure**

```
📁 Student-Burnout-Predictor
│── app.py                  # Main Streamlit application
│── new_data.csv            # Dataset (must be in same directory)
│── README.md               # Documentation
│── requirements.txt        # Dependencies
```

---

## 🛠️ **Installation Instructions**

### 1️⃣ Clone or Download the Project

```bash
git clone <repo_url>
cd Student-Burnout-Predictor
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run the Streamlit App

```bash
streamlit run app.py
```

---

## 📥 **Dataset Requirements**

Your CSV should contain at least:

* `sleep_hours_per_night_avg_`
* `study_hours_per_week`
* `how_heavy_did_your_academic_workload_feel_this_week_`
* `procrastination_level_1_5_`
* `attendance_band`
* `late_night_device_days_0_7_`
* `exercise_days_per_week_0_7_`
* `average_daily_screen_time_hrs_`
* `deadlines_this_week_0_12_`
* `is_this_your_exam_week_`
* `motivation_level_1_5_`
* `burnout_mini_scale` (for training)

---

## 🖼️ **Screenshots**

> *(You can add these later)*

Example placeholders:

### 🔮 Prediction Page

![Prediction Page](screenshots/prediction.png)

### 📈 Model Insights

![Model Insights](screenshots/insights.png)

### 📊 Feature Importances

![Feature Importance](screenshots/importance.png)

---

## 🧭 **Project Goals**

* Help students self-assess burnout early
* Provide data-driven recommendations
* Offer educators insight into burnout patterns
* Encourage mental well-being

---

## ⚠️ Disclaimer

This tool **is not a medical diagnostic system**.
It is a statistical prediction model meant for learning, research, and self-reflection.

If you are experiencing serious stress or burnout, please consult a counselor or mental health professional.

---

## 🤝 Contributing

Open to improvements!
You can add:

* Neural Network model
* Dashboard exporting
* API endpoint
* Additional wellness metrics

---

## 💬 Support

If you need help integrating new features or modifying the ML models, feel free to ask!

---
