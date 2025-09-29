import streamlit as st
import pandas as pd
import pickle
import os

# ---------------------------
# Load Models
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
log_reg_path = os.path.join(BASE_DIR, "..", "models", "log_reg_model.pkl")
rf_model_path = os.path.join(BASE_DIR, "..", "models", "rf_model.pkl")
columns_path = os.path.join(BASE_DIR, "..", "models", "columns.pkl")

with open(log_reg_path, "rb") as f:
    log_reg_model = pickle.load(f)

with open(rf_model_path, "rb") as f:
    rf_model = pickle.load(f)

with open(columns_path, "rb") as f:
    feature_columns = pickle.load(f)

# ---------------------------
# Streamlit App
# ---------------------------
st.title("🚢 Titanic Survival Prediction")

st.sidebar.header("Passenger Info")

def user_input_features():
    Pclass = st.sidebar.selectbox("Passenger Class", [1,2,3])
    Sex = st.sidebar.selectbox("Sex", ["male","female"])
    Age = st.sidebar.slider("Age", 0, 100, 30)
    SibSp = st.sidebar.slider("Siblings/Spouses aboard", 0, 8, 0)
    Parch = st.sidebar.slider("Parents/Children aboard", 0, 6, 0)
    Fare = st.sidebar.slider("Fare", 0.0, 500.0, 32.0)
    Embarked = st.sidebar.selectbox("Port of Embarkation", ["C","Q","S"])
    
    data = {
        "Pclass": Pclass,
        "Sex": Sex,
        "Age": Age,
        "SibSp": SibSp,
        "Parch": Parch,
        "Fare": Fare,
        "Embarked": Embarked
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# One-hot encode categorical features
input_df_encoded = pd.get_dummies(input_df)
for col in feature_columns:
    if col not in input_df_encoded.columns:
        input_df_encoded[col] = 0
input_df_encoded = input_df_encoded[feature_columns]

if st.button("Predict Survival"):
    pred_log = log_reg_model.predict(input_df_encoded)[0]
    pred_rf = rf_model.predict(input_df_encoded)[0]

    st.subheader("Predictions")
    st.write(f"**Logistic Regression Prediction:** {'Survived' if pred_log==1 else 'Did not survive'}")
    st.write(f"**Random Forest Prediction:** {'Survived' if pred_rf==1 else 'Did not survive'}")
