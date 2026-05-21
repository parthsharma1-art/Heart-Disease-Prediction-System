import streamlit as st
import pandas as pd
import joblib as jb



model = jb.load("KNN_heart_disease.pkl")  # Load the trained model from the file "KNN_heart_disease.pkl"
scaler = jb.load("scaler_heart_disease.pkl")  # Load the scaler from the file "scaler_heart_disease.pkl"
expected_columns = jb.load("columns_heart_disease.pkl")  # Load the feature columns



st.title("Heart Disease Prediction App")  # Set the title of the Streamlit app
st.markdown(
    "Please fill in the following details:"
)  # Add a markdown description to the app  


age = st.slider("Age", min_value=18, max_value=100, value=40)  # Input for Age
sex = st.selectbox("Sex", options=["M", "F"])  # Input for Sex
chest_pain_type = st.selectbox("Chest Pain Type",  ["ATA", "NAP", "ASY", "TA"])  # Input for Chest Pain Type
resting_bp = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)  # Input for Resting Blood Pressure
cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)  # Input for Cholesterol
fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1])  # Input for Fasting Blood Sugar
resting_ecg = st.selectbox( "Resting ECG", ["Normal", "ST", "LVH"])  # Input for Resting ECG
max_hr = st.slider("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)  # Input for Max Heart Rate Achieved
exercise_angina = st.selectbox("Exercise Induced Angina", ["N", "Y"])  # Input for Exercise Induced Angina
oldpeak = st.slider("Oldpeak (ST depression induced by exercise)", min_value=0.0, max_value=6.0, value=1.0)  # Input for Oldpeak
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])  # Input for ST Slope


if st.button("Predict"):  # When the "Predict" button is clicked
    raw_data = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_blood_sugar,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,  # One-hot encoding for Sex
        "ChestPainType_" + chest_pain_type: 1,  # One-hot encoding for Chest Pain Type
        "RestingECG_" + resting_ecg: 1,  # One-hot encoding for Resting ECG
        "ExerciseAngina_" + exercise_angina: 1,  # One-hot encoding for Exercise Induced Angina
        "ST_Slope_" + st_slope: 1,  # One-hot encoding for ST Slope
    }
    input_data = pd.DataFrame([raw_data])  # Create a DataFrame from the input data
    for col in expected_columns:  # Ensure all expected columns are present in the input data
        if col not in input_data.columns:
            input_data[col] = 0  # Add missing columns with default value 0
    input_data = input_data[expected_columns]  # Reorder columns to match the expected order

    numeric_cols = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
    input_data[numeric_cols] = scaler.transform(input_data[numeric_cols])  # Scale only numeric columns
    prediction = model.predict(input_data)[0]  # Make a prediction using the loaded model and get the first (and only) prediction
    
    if prediction == 1:  # If the prediction is 1, it indicates the presence of heart disease
        st.error("Prediction: The patient is likely to have heart disease.")    
    else:  # If the prediction is 0, it indicates the absence of heart disease
        st.success("Prediction: The patient is unlikely to have heart disease.")