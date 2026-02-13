import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("diabetes_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.set_page_config(page_title="Diabetes Risk Assessment", page_icon="🏥")

st.title("🏥 Diabetes Risk Assessment System")
st.write("Clinical Decision Support Tool")

# ==============================
# Sidebar Inputs
# ==============================

st.sidebar.header("Patient Health Indicators")

HighBP = 1 if st.sidebar.selectbox("High Blood Pressure", ["No", "Yes"]) == "Yes" else 0
HighChol = 1 if st.sidebar.selectbox("High Cholesterol", ["No", "Yes"]) == "Yes" else 0
CholCheck = 1 if st.sidebar.selectbox("Cholesterol Check in Last 5 Years", ["No", "Yes"]) == "Yes" else 0
BMI = st.sidebar.number_input("BMI", 0.0, 70.0)
Smoker = 1 if st.sidebar.selectbox("Smoker", ["No", "Yes"]) == "Yes" else 0
Stroke = 1 if st.sidebar.selectbox("Stroke History", ["No", "Yes"]) == "Yes" else 0
HeartDiseaseorAttack = 1 if st.sidebar.selectbox("Heart Disease/Attack", ["No", "Yes"]) == "Yes" else 0
PhysActivity = 1 if st.sidebar.selectbox("Physical Activity", ["No", "Yes"]) == "Yes" else 0
Fruits = 1 if st.sidebar.selectbox("Consumes Fruits", ["No", "Yes"]) == "Yes" else 0
Veggies = 1 if st.sidebar.selectbox("Consumes Vegetables", ["No", "Yes"]) == "Yes" else 0
HvyAlcoholConsump = 1 if st.sidebar.selectbox("Heavy Alcohol Consumption", ["No", "Yes"]) == "Yes" else 0
AnyHealthcare = 1 if st.sidebar.selectbox("Healthcare Coverage", ["No", "Yes"]) == "Yes" else 0
NoDocbcCost = 1 if st.sidebar.selectbox("No Doctor Because of Cost", ["No", "Yes"]) == "Yes" else 0
GenHlth = st.sidebar.slider("General Health (1=Excellent to 5=Poor)", 1, 5)
MentHlth = st.sidebar.number_input("Poor Mental Health Days (0-30)", 0, 30)
PhysHlth = st.sidebar.number_input("Poor Physical Health Days (0-30)", 0, 30)
DiffWalk = 1 if st.sidebar.selectbox("Difficulty Walking", ["No", "Yes"]) == "Yes" else 0
Sex = 1 if st.sidebar.selectbox("Male?", ["No", "Yes"]) == "Yes" else 0
Age = st.sidebar.slider("Age Category (1-13)", 1, 13)
Education = st.sidebar.slider("Education Level (1-6)", 1, 6)
Income = st.sidebar.slider("Income Level (1-8)", 1, 8)

# ==============================
# Prediction Button (Main Area)
# ==============================

if st.button("Predict Diabetes Risk"):

    input_data = pd.DataFrame([{
        "HighBP": HighBP,
        "HighChol": HighChol,
        "CholCheck": CholCheck,
        "BMI": BMI,
        "Smoker": Smoker,
        "Stroke": Stroke,
        "HeartDiseaseorAttack": HeartDiseaseorAttack,
        "PhysActivity": PhysActivity,
        "Fruits": Fruits,
        "Veggies": Veggies,
        "HvyAlcoholConsump": HvyAlcoholConsump,
        "AnyHealthcare": AnyHealthcare,
        "NoDocbcCost": NoDocbcCost,
        "GenHlth": GenHlth,
        "MentHlth": MentHlth,
        "PhysHlth": PhysHlth,
        "DiffWalk": DiffWalk,
        "Sex": Sex,
        "Age": Age,
        "Education": Education,
        "Income": Income
    }])

    # Recreate engineered features
    input_data["BMI_Age"] = input_data["BMI"] * input_data["Age"]
    input_data["BP_Chol"] = input_data["HighBP"] * input_data["HighChol"]
    input_data["Lifestyle_Risk"] = (
        input_data["Smoker"] +
        input_data["PhysActivity"] +
        input_data["HvyAlcoholConsump"]
    )

    # Ensure correct column order
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("---")

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")

    st.info(f"Risk Probability: {round(probability * 100, 2)}%")

