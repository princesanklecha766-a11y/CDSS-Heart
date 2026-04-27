import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="CDSS App", layout="centered")

st.title("🩺 AI-Based Clinical Decision Support System")
st.write("Heart Disease Risk Prediction")

# Inputs
age = st.slider("Age", 20, 80, 40)
chol = st.slider("Cholesterol", 100, 400, 200)
bp = st.slider("Blood Pressure", 80, 200, 120)
hr = st.slider("Max Heart Rate", 60, 200, 120)
cp = st.selectbox("Chest Pain Type", [0,1,2,3])

# Prediction
if st.button("Predict"):
    input_data = np.array([[age, chol, bp, hr, cp]])
    result = model.predict(input_data)

    if result[0] == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")