import streamlit as st
import pandas as pd
import pickle
from src.data_preprocessing import load_data, preprocess_data
from src.train_model import train_ridge, save_model, load_model
from src.evaluate import save_predictions
import os

# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="Air Quality Prediction (Ridge Regression)", layout="centered")

st.title("🌍 Air Quality Index Prediction")
st.write("This app trains a Ridge Regression model (L2) to predict Air Quality Index from given data.")

# Sidebar for navigation
menu = ["Train Model", "Predict on Test Data", "Upload CSV for Prediction"]
choice = st.sidebar.radio("Choose Action", menu)

# Paths
train_path = os.path.join("data", "train.csv")
test_path = os.path.join("data", "test.csv")
model_path = os.path.join("models", "ridge_model.pkl")

target_col = "AirIndex"   # ⚠️ Change this to the actual target column name

# ------------------------------
# TRAIN MODEL
# ------------------------------
if choice == "Train Model":
    st.subheader("🔧 Train Ridge Regression Model")

    alpha_val = st.slider("Select Ridge Alpha (Regularization strength)", 0.1, 50.0, 10.0, 0.1)

    if st.button("Train Model"):
        train_df, test_df = load_data(train_path, test_path)
        X_train, X_val, y_train, y_val, X_test, scaler = preprocess_data(
            train_df, test_df, target_col
        )
        model = train_ridge(X_train, y_train, X_val, y_val, alpha=alpha_val)
        save_model(model, model_path)
        st.success(f"✅ Model trained and saved at {model_path}")

# ------------------------------
# PREDICT ON TEST DATA
# ------------------------------
elif choice == "Predict on Test Data":
    st.subheader("📊 Generate Predictions on Test Dataset")

    if os.path.exists(model_path):
        model = load_model(model_path)
        _, test_df = load_data(train_path, test_path)
        train_df, test_df = load_data(train_path, test_path)
        _, _, _, _, X_test, _ = preprocess_data(train_df, test_df, target_col)
        save_predictions(model, X_test, "outputs/predictions.csv")

        preds = pd.read_csv("outputs/predictions.csv")
        st.dataframe(preds.head(10))
        st.download_button("⬇️ Download Predictions", preds.to_csv(index=False), "predictions.csv")
    else:
        st.error("⚠️ Train a model first!")

# ------------------------------
# UPLOAD CSV FOR PREDICTION
# ------------------------------
elif choice == "Upload CSV for Prediction":
    st.subheader("📂 Upload your dataset for predictions")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        input_df = pd.read_csv(uploaded_file)
        st.write("Uploaded Data Preview:", input_df.head())

        if os.path.exists(model_path):
            model = load_model(model_path)
            input_df = input_df.fillna(input_df.mean())
            preds = model.predict(input_df)
            result = pd.DataFrame({"AirIndex_Prediction": preds})
            st.dataframe(result.head(10))
            st.download_button("⬇️ Download Predictions", result.to_csv(index=False), "predictions.csv")
        else:
            st.error("⚠️ Train a model first before uploading custom data!")
