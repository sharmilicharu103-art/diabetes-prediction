import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("Diabetes Prediction Using ANN")
st.write("Enter the details below to get a model prediction.")

@st.cache_resource
def load_files():
    model = load_model("diabetes_model.h5")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_files()
    st.success("Model and scaler loaded successfully!")
except Exception as e:
    st.error(f"Loading error: {e}")
    st.stop()

st.subheader("Enter Patient Details")

pregnancies = st.number_input("Pregnancies", 0, 20, 1)
glucose = st.number_input("Glucose", 0, 300, 120)
blood_pressure = st.number_input("Blood Pressure", 0, 200, 70)
skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
insulin = st.number_input("Insulin", 0, 1000, 80)
bmi = st.number_input("BMI", 0.0, 100.0, 25.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = st.number_input("Age", 1, 120, 30)

if st.button("Predict"):
    input_data = pd.DataFrame(
        [[pregnancies, glucose, blood_pressure, skin_thickness,
          insulin, bmi, dpf, age]],
        columns=[
            "Pregnancies", "Glucose", "BloodPressure",
            "SkinThickness", "Insulin", "BMI",
            "DiabetesPedigreeFunction", "Age"
        ]
    )

    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data, verbose=0)

    st.subheader("Prediction Result")

    if prediction[0][0] >= 0.5:
        st.warning("Model prediction: Class 1")
    else:
        st.success("Model prediction: Class 0")

    st.caption("Educational demonstration only. Not for medical decisions.")
