# src/model_training.py

import pandas as pd
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(BASE_DIR, "..", "data", "processed", "train_processed.csv")
test_path = os.path.join(BASE_DIR, "..", "data", "processed", "test_processed.csv")
models_dir = os.path.join(BASE_DIR, "..", "models")

# Create models folder if not exists
os.makedirs(models_dir, exist_ok=True)

# -----------------------------
# Load processed data
# -----------------------------
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# -----------------------------
# Features & target
# -----------------------------
X = train_df.drop("Survived", axis=1)
y = train_df["Survived"]

# -----------------------------
# Encode categorical features
# -----------------------------
for col in X.select_dtypes(include="object").columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    # Save label encoders
    with open(os.path.join(models_dir, f"{col}_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# Train models
# -----------------------------
# Logistic Regression
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
y_pred_lr = log_reg.predict(X_val)
acc_lr = accuracy_score(y_val, y_pred_lr)
print(f"Logistic Regression Accuracy: {acc_lr*100:.2f}%")

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_val)
acc_rf = accuracy_score(y_val, y_pred_rf)
print(f"Random Forest Accuracy: {acc_rf*100:.2f}%")

# -----------------------------
# Save models
# -----------------------------
with open(os.path.join(models_dir, "log_reg_model.pkl"), "wb") as f:
    pickle.dump(log_reg, f)

with open(os.path.join(models_dir, "rf_model.pkl"), "wb") as f:
    pickle.dump(rf_model, f)

# Save training columns order for Streamlit
with open(os.path.join(models_dir, "columns.pkl"), "wb") as f:
    pickle.dump(list(X.columns), f)

print("✅ Models and columns saved successfully in 'models/' folder!")
