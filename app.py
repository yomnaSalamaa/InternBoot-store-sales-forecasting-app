import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# Load the trained Ridge model
model = joblib.load("ridge_model.pkl")

st.title("🛍 Store Sales Forecasting App")
st.write("Predict daily sales using Ridge Regression (Regularized Model).")

# --- User Input Section ---
st.sidebar.header("Enter Store Information")

store_nbr = st.sidebar.number_input("Store Number", min_value=1, max_value=54, value=1)

# Use actual product families from dataset
families = [
    'AUTOMOTIVE', 'BABY CARE', 'BEAUTY', 'BEVERAGES', 'BOOKS',
    'BREAD/BAKERY', 'CELEBRATION', 'CLEANING', 'DAIRY', 'DELI', 'EGGS',
    'FROZEN FOODS', 'GROCERY I', 'GROCERY II', 'HARDWARE',
    'HOME AND KITCHEN I', 'HOME AND KITCHEN II', 'HOME APPLIANCES',
    'HOME CARE', 'LADIESWEAR', 'LAWN AND GARDEN', 'LINGERIE',
    'LIQUOR,WINE,BEER', 'MAGAZINES', 'MEATS', 'PERSONAL CARE',
    'PET SUPPLIES', 'PLAYERS AND ELECTRONICS', 'POULTRY',
    'PREPARED FOODS', 'PRODUCE', 'SCHOOL AND OFFICE SUPPLIES', 'SEAFOOD'
]
family = st.sidebar.selectbox("Product Family", families, index=0)

onpromotion = st.sidebar.number_input("Items on Promotion", min_value=0, value=0)
date_input = st.sidebar.date_input("Select Date", datetime(2017, 8, 1))

# Create input DataFrame
input_data = pd.DataFrame({
    "store_nbr": [store_nbr],
    "family": [family],
    "onpromotion": [onpromotion],
    "date": [pd.to_datetime(date_input)]
})

# --- Preprocessing (match training setup) ---
input_data["day"] = input_data["date"].dt.day
input_data["month"] = input_data["date"].dt.month
input_data["year"] = input_data["date"].dt.year
input_data = input_data.drop(columns=["date"])

# One-hot encode categorical column(s)
input_data = pd.get_dummies(input_data)

# Align columns with the model’s training features
model_features = model.named_steps["scaler"].feature_names_in_
for col in model_features:
    if col not in input_data.columns:
        input_data[col] = 0
input_data = input_data[model_features]

# --- Make Prediction ---
prediction = model.predict(input_data)[0]

st.subheader("💰 Predicted Sales")
st.metric(label="Forecasted Sales ($)", value=f"{prediction:,.2f}")

st.write("This prediction is based on Ridge Regression trained on historical store sales data.")
