# 🚢 Titanic Data Preprocessing & Baseline ML Pipeline

## 📌 Executive Summary
This project delivers a robust, production-ready data preprocessing pipeline
for the Titanic dataset, transforming raw data into a structured, machine-learning-ready format.

Additionally, a baseline Logistic Regression model is implemented to validate
the effectiveness of preprocessing steps.

---

## 🎯 Objectives
- Clean and preprocess raw dataset
- Handle missing values efficiently
- Encode categorical variables
- Detect and remove outliers
- Standardize numerical features
- Validate preprocessing using ML model

---

## 🏗️ Architecture Overview

Raw Data → Cleaning → Encoding → Outlier Removal → Scaling → Visualization → Model Validation

---

## ⚙️ Tech Stack
- Python
- Pandas, NumPy
- Seaborn, Matplotlib
- Scikit-learn

---

## 📊 Key Features

### ✅ Data Cleaning
- Median imputation (Age)
- Mode imputation (Embarked)
- Cabin treated as categorical placeholder

### ✅ Feature Engineering
- Label Encoding (Sex)
- One-Hot Encoding (Embarked)

### ✅ Outlier Handling
- IQR method applied to Fare

### ✅ Feature Scaling
- StandardScaler applied to numerical features

### ✅ Visualization
- Missing value heatmaps
- Boxplots (before/after)
- Feature distributions
- Correlation heatmap

### ✅ Model Validation
- Logistic Regression baseline
- Accuracy & classification report

---

## 📁 Project Structure
