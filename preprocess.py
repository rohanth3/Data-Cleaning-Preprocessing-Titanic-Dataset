"""
Titanic Dataset - End-to-End Data Preprocessing & Baseline Modeling Pipeline

Author: Rohanth
Version: 1.0
Date: 2026

Overview:
This module implements a complete preprocessing pipeline for the Titanic dataset,
covering data ingestion, cleaning, transformation, visualization, and validation
through a baseline machine learning model.

Business Objective:
Transform raw, inconsistent data into a structured, model-ready dataset
to improve downstream predictive performance and reliability.

Pipeline Capabilities:
- Missing value handling with domain-appropriate strategies
- Categorical encoding (Label + One-Hot)
- Outlier detection using IQR
- Feature scaling using Standardization
- Data visualization for diagnostics
- Baseline Logistic Regression model validation

Dependencies:
pandas, numpy, matplotlib, seaborn, scikit-learn

Execution:
python preprocess.py
"""

# =========================
# IMPORTS & CONFIGURATION
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import os

# Ensure output directory exists
os.makedirs('plots', exist_ok=True)

# Apply consistent visualization theme
sns.set_theme(style="darkgrid")


# =========================
# DATA INGESTION
# =========================

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load dataset and perform initial exploratory diagnostics.

    Args:
        filepath (str): Path to dataset CSV file

    Returns:
        pd.DataFrame: Loaded dataset
    """
    df = pd.read_csv(filepath)

    print("=" * 60)
    print("STEP 1: DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nStatistical Summary:\n", df.describe())

    return df


# =========================
# MISSING VALUE ANALYSIS
# =========================

def plot_missing_before(df: pd.DataFrame) -> None:
    """
    Visualize missing data before preprocessing.

    Saves:
        plots/missing_before.png
    """
    plt.figure(figsize=(12, 5))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
    plt.title("Missing Values — Before Cleaning")
    plt.savefig('plots/missing_before.png')
    plt.close()


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values using statistically appropriate strategies.

    Strategy:
    - Age: Median (robust against skew)
    - Embarked: Mode (categorical)
    - Cabin: Replace with 'Unknown'

    Returns:
        pd.DataFrame: Cleaned dataset
    """
    print("\n[INFO] Handling Missing Values...")

    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    df['Cabin'].fillna('Unknown', inplace=True)

    return df


def plot_missing_after(df: pd.DataFrame) -> None:
    """
    Visualize missing data after preprocessing.

    Saves:
        plots/missing_after.png
    """
    plt.figure(figsize=(12, 5))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
    plt.title("Missing Values — After Cleaning")
    plt.savefig('plots/missing_after.png')
    plt.close()


# =========================
# FEATURE ENGINEERING
# =========================

def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert categorical features into numerical format.

    Techniques:
    - Label Encoding: Binary categorical variables (Sex)
    - One-Hot Encoding: Nominal variables (Embarked)

    Returns:
        pd.DataFrame: Transformed dataset
    """
    print("\n[INFO] Encoding Features...")

    # Binary encoding
    df['Sex'] = LabelEncoder().fit_transform(df['Sex'])

    # One-hot encoding
    df = pd.get_dummies(df, columns=['Embarked'], prefix='Embarked')

    # Drop non-informative features
    df.drop(['Name', 'Ticket', 'PassengerId', 'Cabin'], axis=1, inplace=True)

    return df


# =========================
# OUTLIER MANAGEMENT
# =========================

def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove outliers using Interquartile Range (IQR) method.

    Focus Feature:
    - Fare (high variance and skew)

    Returns:
        pd.DataFrame: Filtered dataset
    """
    print("\n[INFO] Removing Outliers...")

    Q1 = df['Fare'].quantile(0.25)
    Q3 = df['Fare'].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    return df[(df['Fare'] >= lower) & (df['Fare'] <= upper)]


# =========================
# FEATURE SCALING
# =========================

def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize numerical features.

    Formula:
        z = (x - mean) / std

    Returns:
        pd.DataFrame: Scaled dataset
    """
    print("\n[INFO] Scaling Features...")

    scaler = StandardScaler()
    df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

    return df


# =========================
# VISUAL ANALYTICS
# =========================

def plot_distributions(df: pd.DataFrame) -> None:
    """Plot feature distributions."""
    df.hist(figsize=(12, 8))
    plt.savefig('plots/distributions.png')
    plt.close()


def plot_correlation(df: pd.DataFrame) -> None:
    """Plot correlation heatmap."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
    plt.savefig('plots/correlation.png')
    plt.close()


# =========================
# MODEL VALIDATION
# =========================

def train_baseline_model(df: pd.DataFrame) -> None:
    """
    Train a baseline Logistic Regression model.

    Purpose:
    Validate preprocessing effectiveness.

    Outputs:
    - Accuracy score
    - Classification report
    """
    print("\n[INFO] Training Baseline Model...")

    X = df.drop('Survived', axis=1)
    y = df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nAccuracy:", accuracy_score(y_test, predictions))
    print("\nClassification Report:\n", classification_report(y_test, predictions))


# =========================
# MAIN EXECUTION PIPELINE
# =========================

if __name__ == "__main__":

    df_original = load_data("Titanic-Dataset.csv")

    plot_missing_before(df_original)

    df = df_original.copy()
    df = handle_missing(df)

    plot_missing_after(df)

    df = encode_features(df)
    df = remove_outliers(df)
    df = scale_features(df)

    plot_distributions(df)
    plot_correlation(df)

    train_baseline_model(df)

    df.to_csv("Cleaned_Titanic_Data.csv", index=False)

    print("\n[SUCCESS] Pipeline executed successfully.")