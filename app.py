import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("model/wine_cultivar_model.pkl")
scaler = joblib.load("model/wine_scaler.pkl")

st.title("Wine Cultivar Origin Prediction")
st.write("Enter wine chemical properties to predict its cultivar:")

# Input fields
alcohol = st.number_input("Alcohol", min_value=10.0, max_value=15.0, value=12.5)
malic_acid = st.number_input("Malic Acid", min_value=0.0, max_value=6.0, value=2.0)
flavanoids = st.number_input("Flavanoids", min_value=0.0, max_value=5.0, value=2.0)
color_intensity = st.number_input("Color Intensity", min_value=0.0, max_value=15.0, value=5.0)
hue = st.number_input("Hue", min_value=0.0, max_value=2.0, value=1.0)
proline = st.number_input("Proline", min_value=300, max_value=2000, value=1000)

# Predict button
if st.button("Predict Cultivar"):
    # Create input array
    input_data = np.array([[alcohol, malic_acid, flavanoids, color_intensity, hue, proline]])
    
    # Scale input
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    
    # Map numeric label to cultivar
    cultivar_map = {0: "Cultivar 0", 1: "Cultivar 1", 2: "Cultivar 2"}
    st.success(f"Predicted Wine Cultivar: {cultivar_map[prediction]}")
