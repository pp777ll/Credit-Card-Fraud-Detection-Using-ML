import pandas as pd
import joblib


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("datasets/indian_transactions.csv")

print("Original dataset shape:", df.shape)


# ==========================================
# 2. CONVERT DATE/TIME
# ==========================================

df["trans_datetime"] = pd.to_datetime(df["trans_datetime"])
df["trans_date"] = pd.to_datetime(df["trans_date"])

df["trans_time"] = pd.to_datetime(
    df["trans_time"],
    format="%H:%M:%S"
).dt.time


# ==========================================
# 3. CREATE TIME FEATURES
# ==========================================

df["transaction_hour"] = df["trans_datetime"].dt.hour
df["transaction_day"] = df["trans_datetime"].dt.day
df["transaction_month"] = df["trans_datetime"].dt.month
df["transaction_dayofweek"] = df["trans_datetime"].dt.dayofweek

df["is_weekend"] = df["transaction_dayofweek"].isin([5, 6]).astype(int)


# ==========================================
# 4. SELECT ML FEATURES
# ==========================================

features = [
    "gender",
    "age",
    "job",
    "state",
    "merchant",
    "category",
    "payment_method",
    "amt_inr",
    "transaction_hour",
    "transaction_day",
    "transaction_month",
    "transaction_dayofweek",
    "is_weekend"
]

X = df[features]

y = df["is_fraud"]


# ==========================================
# 5. IDENTIFY CATEGORICAL FEATURES
# ==========================================

categorical_features = [
    "gender",
    "job",
    "state",
    "merchant",
    "category",
    "payment_method"
]

numerical_features = [
    "age",
    "amt_inr",
    "transaction_hour",
    "transaction_day",
    "transaction_month",
    "transaction_dayofweek",
    "is_weekend"
]


from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================
# 6. TRAIN-TEST SPLIT BEFORE PREPROCESSING
# ==========================================

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 7. PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)


# ==========================================
# 8. FIT ON TRAINING DATA
# ==========================================

X_train = preprocessor.fit_transform(X_train_raw)

X_test = preprocessor.transform(X_test_raw)


# ==========================================
# 9. DISPLAY ENCODED DATA
# ==========================================

print("\n===== ORIGINAL FEATURES =====")
print(X.shape)

print("\n===== ENCODED FEATURES =====")
print(X_train.shape)

print("\n===== TEST ENCODED FEATURES =====")
print(X_test.shape)

print("\n===== TARGET =====")
print(y.shape)


# ==========================================
# 10. DISPLAY SPLIT RESULTS
# ==========================================

print("\n===== TRAINING DATA =====")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\n===== TESTING DATA =====")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("\n===== TRAINING FRAUD DISTRIBUTION =====")
print(y_train.value_counts())

print("\n===== TESTING FRAUD DISTRIBUTION =====")
print(y_test.value_counts())
# ==========================================
# 11. TRAIN RANDOM FOREST MODEL
# ==========================================

print("\n===== TRAINING RANDOM FOREST =====")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Random Forest training completed successfully!")
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 12. MAKE PREDICTIONS
# ==========================================

print("\n===== MAKING PREDICTIONS =====")

y_pred = model.predict(X_test)


# ==========================================
# 13. CALCULATE PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)


print("\n===== MODEL PERFORMANCE =====")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")


# ==========================================
# 14. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\n===== CONFUSION MATRIX =====")
print(cm)


# ==========================================
# 15. CLASSIFICATION REPORT
# ==========================================

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))
import joblib


# ==========================================
# 16. SAVE MODEL
# ==========================================

joblib.dump(model, "models/random_forest_fraud_model.pkl")

print("\n===== MODEL SAVED =====")
print("models/random_forest_fraud_model.pkl")
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 17. CONFUSION MATRIX GRAPH
# ==========================================

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Genuine", "Fraud"],
    yticklabels=["Genuine", "Fraud"]
)

plt.title("Credit Card Fraud Detection - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "graphs/confusion_matrix.png",
    dpi=300
)

plt.show()


# ==========================================
# 18. PERFORMANCE METRICS GRAPH
# ==========================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

values = [
    accuracy,
    precision,
    recall,
    f1
]

plt.figure(figsize=(8, 5))

plt.bar(metrics, values)

plt.ylim(0, 1)

plt.title("Random Forest Model Performance")
plt.ylabel("Score")

for i, value in enumerate(values):
    plt.text(
        i,
        value + 0.02,
        f"{value:.2f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    "graphs/model_performance.png",
    dpi=300
)

plt.show()

print("\n===== GRAPHS SAVED =====")
print("graphs/confusion_matrix.png")
print("graphs/model_performance.png")
from sklearn.linear_model import LogisticRegression


# ==========================================
# 19. TRAIN LOGISTIC REGRESSION
# ==========================================

print("\n===== TRAINING LOGISTIC REGRESSION =====")

logistic_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train, y_train)

print("Logistic Regression training completed!")


# ==========================================
# 20. LOGISTIC REGRESSION PREDICTIONS
# ==========================================

logistic_pred = logistic_model.predict(X_test)


# ==========================================
# 21. LOGISTIC REGRESSION PERFORMANCE
# ==========================================

logistic_accuracy = accuracy_score(y_test, logistic_pred)
logistic_precision = precision_score(y_test, logistic_pred)
logistic_recall = recall_score(y_test, logistic_pred)
logistic_f1 = f1_score(y_test, logistic_pred)


print("\n===== LOGISTIC REGRESSION PERFORMANCE =====")

print(f"Accuracy  : {logistic_accuracy:.4f}")
print(f"Precision : {logistic_precision:.4f}")
print(f"Recall    : {logistic_recall:.4f}")
print(f"F1-Score  : {logistic_f1:.4f}")
joblib.dump(
    logistic_model,
    "models/logistic_regression_fraud_model.pkl"
)

print("\n===== LOGISTIC REGRESSION MODEL SAVED =====")
print("models/logistic_regression_fraud_model.pkl")
# ============================================================
# TESTING ONE TRANSACTION WITH PROBABILITY
# ============================================================

print("\n===== TESTING ONE TRANSACTION =====")

sample_transaction = X_test_raw.iloc[[0]]

sample_processed = preprocessor.transform(sample_transaction)

sample_prediction = logistic_model.predict(sample_processed)

sample_probability = logistic_model.predict_proba(
    sample_processed
)[0]

genuine_probability = sample_probability[0]
fraud_probability = sample_probability[1]


if sample_prediction[0] == 1:
    prediction = "FRAUD"
else:
    prediction = "GENUINE"


print("Prediction:", prediction)
print(f"Genuine Probability: {genuine_probability * 100:.2f}%")
print(f"Fraud Probability: {fraud_probability * 100:.2f}%")
joblib.dump(preprocessor, "models/preprocessor.pkl")

print("Preprocessor saved successfully!")