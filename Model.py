# =========================================================
# HEART DISEASE PREDICTION FINAL PROJECT
# =========================================================

# ======================
# Import Required Libraries
# ======================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)

# Machine Learning Models
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Basic Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
import sheryanalysis as sa

warnings.filterwarnings("ignore")

# =========================================================
# Load Dataset
# =========================================================

# Read CSV relative to this script's directory so the script works when run from anywhere
BASE_DIR = Path(__file__).resolve().parent
heart_csv_path = BASE_DIR.parent / "Project 2 Linear Reg" / "heart.csv"
data = pd.read_csv(heart_csv_path)  # It will read the csv file and store it in `data`.
print("First 5 Rows:")
print(data.head())

# =========================================================
# Dataset Analysis
# =========================================================

print("\nDataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

print("\nSheryAnalysis Report:")
print(sa.analyze(data))

# =========================================================
# Data Visualization
# =========================================================

# Sex Distribution
sns.countplot(x=data["Sex"])
plt.title("Sex Distribution")
plt.show()

# Chest Pain Type Distribution
sns.countplot(x=data["ChestPainType"])
plt.title("Chest Pain Type Distribution")
plt.show()

# Chest Pain vs Heart Disease  (we are checking the distribution of chest pain type with respect to heart disease)
sns.countplot(x=data["ChestPainType"], hue=data["HeartDisease"])
plt.title("Chest Pain Type vs Heart Disease")
plt.show()

# Age vs Heart Disease
sns.boxplot(x=data["HeartDisease"], y=data["Age"], data=data)
plt.title("Age Distribution vs Heart Disease")
plt.show()

# RestingBP vs Heart Disease
sns.violinplot(x=data["HeartDisease"], y=data["RestingBP"], data=data)
plt.title("RestingBP vs Heart Disease")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# =========================================================
# Data Preprocessing
# =========================================================

# One Hot Encoding (for categorical variables) ( it increases the number of columns in the dataset by creating new columns for each category in the categorical variable.)
data_encode = pd.get_dummies(data, drop_first=True)

print("\nEncoded Columns:")
print(data_encode.columns)

# Convert Boolean to Integer
data_encode = data_encode.astype(int)

# =========================================================
# Feature Scaling (we are scaling the numeric features to have a mean of 0 and a standard deviation of 1, which helps in improving the performance of many machine learning algorithms.)
# =========================================================

numeric_cols = [
    "Age",
    "RestingBP",
    "Cholesterol",
    "MaxHR",
    "Oldpeak",
]

scaler = StandardScaler()

data_encode[numeric_cols] = scaler.fit_transform(data_encode[numeric_cols])

print("\nScaled Dataset:")
print(data_encode.head())

# =========================================================
# Define Features and Target
# =========================================================

X = data_encode.drop("HeartDisease", axis=1)

y = data_encode["HeartDisease"]

# =========================================================
# Train Test Split
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# =========================================================
# Machine Learning Models
# =========================================================

models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM": SVC(),  # Support Vector Classifier
}

# =========================================================
# Model Training and Evaluation
# =========================================================

result = []  # To store the results of each model for comparison

for (
    name,
    model,
) in (
    models.items()
):  # name = key  ["Logistic Regression"] , and model = value like LogisticRegression() and so on.

    print("\n=================================================")
    print(f"Model : {name}")
    print("=================================================")

    # Train Model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # F1 Score
    f1 = f1_score(y_test, y_pred)

    result.append(
        {
            "Model": name,
            "Accuracy": round(accuracy, 4),
            "F1 Score": round(f1, 4),
        }
    )  # Append the model name and accuracy to the result list

    print(f"Accuracy Score : {accuracy:.4f}")
    print(f"F1 Score       : {f1:.4f}")

    # Confusion Matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


print("\n=================================================")
print("Model Comparison:")
print("=================================================")
result_df = pd.DataFrame(result)
print(result_df.sort_values(by="Accuracy", ascending=False))





# =========================================================
# Final Best Model (Example: Logistic Regression)
# =========================================================

final_model = LogisticRegression()

final_model.fit(X_train, y_train)

# =========================================================
# Custom Patient Prediction
# =========================================================

# Example Patient Data
sample_patient = X.iloc[0:1]

prediction = final_model.predict(sample_patient)

print("\n=================================================")
print("Final Prediction")
print("=================================================")

if prediction[0] == 1:
    print("Patient Has Heart Disease")
else:
    print("Patient Does NOT Have Heart Disease")
