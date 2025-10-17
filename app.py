import streamlit as st
import numpy as np
import joblib

# Load the trained model
model = joblib.load('breast_cancer_model.pkl')

st.set_page_config(page_title="Breast Cancer Detection", layout="wide")
st.title("🔬 Breast Cancer Detection App")
st.markdown("Enter the 30 diagnostic feature values below to predict whether the tumor is malignant or benign.")

# Create input fields for 30 features
st.header("Mean Values")
radius_mean = st.number_input("Radius Mean")
texture_mean = st.number_input("Texture Mean")
perimeter_mean = st.number_input("Perimeter Mean")
area_mean = st.number_input("Area Mean")
smoothness_mean = st.number_input("Smoothness Mean")
compactness_mean = st.number_input("Compactness Mean")
concavity_mean = st.number_input("Concavity Mean")
concave_points_mean = st.number_input("Concave Points Mean")
symmetry_mean = st.number_input("Symmetry Mean")
fractal_dimension_mean = st.number_input("Fractal Dimension Mean")

st.header("Standard Error (SE) Values")
radius_se = st.number_input("Radius SE")
texture_se = st.number_input("Texture SE")
perimeter_se = st.number_input("Perimeter SE")
area_se = st.number_input("Area SE")
smoothness_se = st.number_input("Smoothness SE")
compactness_se = st.number_input("Compactness SE")
concavity_se = st.number_input("Concavity SE")
concave_points_se = st.number_input("Concave Points SE")
symmetry_se = st.number_input("Symmetry SE")
fractal_dimension_se = st.number_input("Fractal Dimension SE")

st.header("Worst Values")
radius_worst = st.number_input("Radius Worst")
texture_worst = st.number_input("Texture Worst")
perimeter_worst = st.number_input("Perimeter Worst")
area_worst = st.number_input("Area Worst")
smoothness_worst = st.number_input("Smoothness Worst")
compactness_worst = st.number_input("Compactness Worst")
concavity_worst = st.number_input("Concavity Worst")
concave_points_worst = st.number_input("Concave Points Worst")
symmetry_worst = st.number_input("Symmetry Worst")
fractal_dimension_worst = st.number_input("Fractal Dimension Worst")

# Prepare input for prediction
input_data = np.array([[
    radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean,
    compactness_mean, concavity_mean, concave_points_mean, symmetry_mean, fractal_dimension_mean,
    radius_se, texture_se, perimeter_se, area_se, smoothness_se,
    compactness_se, concavity_se, concave_points_se, symmetry_se, fractal_dimension_se,
    radius_worst, texture_worst, perimeter_worst, area_worst, smoothness_worst,
    compactness_worst, concavity_worst, concave_points_worst, symmetry_worst, fractal_dimension_worst
]])

# Predict button
if st.button("🔍 Predict"):
    prediction = model.predict(input_data)
    result = "Malignant" if prediction[0] == 1 else "Benign"
    st.success(f"🩺 Prediction: The tumor is likely **{result}**")
