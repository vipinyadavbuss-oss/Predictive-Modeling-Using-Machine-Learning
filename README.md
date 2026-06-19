# Predictive-Modeling-Using-Machine-Learning
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# STEP 2: LOAD DATASET

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

dataset = load_breast_cancer()

X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

y = dataset.target

print("\nDataset Loaded Successfully!")
print("Number of Rows :", X.shape[0])
print("Number of Columns :", X.shape[1])

# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)

print("\n" + "=" * 60)
print("DATA EXPLORATION")
print("=" * 60)

print("\nFirst 5 Rows:")
print(X.head())

print("\nDataset Information:")
print(X.info())

print("\nStatistical Summary:")
print(X.describe())

# STEP 4: CHECK MISSING VALUES

print("\n" + "=" * 60)
print("MISSING VALUES CHECK")
print("=" * 60)

missing_values = X.isnull().sum()

print(missing_values)

print("\nTotal Missing Values:", missing_values.sum())

# STEP 5: CORRELATION HEATMAP

plt.figure(figsize=(12, 10))

sns.heatmap(
    X.corr(),
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")
plt.show()

# STEP 6: TRAIN-TEST SPLIT

print("\n" + "=" * 60)
print("TRAIN-TEST SPLIT")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training Samples :", X_train.shape[0])
print("Testing Samples  :", X_test.shape[0])

# ============================================================
# STEP 7: DECISION TREE MODEL
# ============================================================

print("\n" + "=" * 60)
print("DECISION TREE MODEL")
print("=" * 60)

decision_tree = DecisionTreeClassifier(
    random_state=42
)

decision_tree.fit(X_train, y_train)

dt_predictions = decision_tree.predict(X_test)

dt_accuracy = accuracy_score(
    y_test,
    dt_predictions
)

print("Decision Tree Accuracy:",
      round(dt_accuracy * 100, 2), "%")

# ============================================================
# STEP 8: RANDOM FOREST MODEL
# ============================================================

print("\n" + "=" * 60)
print("RANDOM FOREST MODEL")
print("=" * 60)

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(X_train, y_train)

rf_predictions = random_forest.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

print("Random Forest Accuracy:",
      round(rf_accuracy * 100, 2), "%")

# ============================================================
# STEP 9: CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        rf_predictions
    )
)

# ============================================================
# STEP 10: CONFUSION MATRIX
# ============================================================

print("\nGenerating Confusion Matrix...")

cm = confusion_matrix(
    y_test,
    rf_predictions
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")

plt.show()

# ============================================================
# STEP 11: ROC CURVE
# ============================================================

print("\nGenerating ROC Curve...")

rf_probabilities = random_forest.predict_proba(X_test)[:, 1]

fpr, tpr, threshold = roc_curve(
    y_test,
    rf_probabilities
)

roc_auc = auc(
    fpr,
    tpr
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC Score = {roc_auc:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.show()

# ============================================================
# STEP 12: FEATURE IMPORTANCE
# ============================================================

print("\nDisplaying Important Features...")

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": random_forest.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features")

plt.show()

# ============================================================
# STEP 13: MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

comparison = pd.DataFrame({
    "Model": [
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        dt_accuracy,
        rf_accuracy
    ]
})

print(comparison)

plt.figure(figsize=(7, 5))

sns.barplot(
    data=comparison,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")

plt.show()

# ============================================================
# STEP 14: FINAL CONCLUSION
# ============================================================

best_model = comparison.loc[
    comparison["Accuracy"].idxmax(),
    "Model"
]

best_accuracy = comparison["Accuracy"].max()

print("\n" + "=" * 60)
print("PROJECT CONCLUSION")
print("=" * 60)

print(f"Best Performing Model : {best_model}")
print(f"Highest Accuracy      : {best_accuracy:.4f}")

print("\nProject Completed Successfully!")
