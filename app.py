import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ============================
# Load Saved Model Artifacts
# ============================
model = joblib.load("new_final_model.pkl")
scaler = joblib.load("new_scaler.pkl")
label_encoders = joblib.load("new_label_encoders.pkl")
optimal_threshold = float(np.load("new_final_threshold.npy"))

feature_order = list(model.feature_names_in_)

numeric_cols = [
    "age", "academic_pressure", "work_pressure", "cgpa",
    "study_satisfaction", "job_satisfaction",
    "work_study_hours", "sleep_hours", "financial_stress"
]

categorical_cols = list(label_encoders.keys())

# ============================
# Prediction Function
# ============================
def predict(input_data):
    X_new = pd.DataFrame([input_data])

    # Ensure all required columns exist
    for col in feature_order:
        if col not in X_new.columns:
            if col in categorical_cols:
                X_new[col] = label_encoders[col].classes_[0]
            else:
                X_new[col] = 0.0

    # Label encode categorical features
    for col in categorical_cols:
        le = label_encoders[col]
        X_new[col] = X_new[col].astype(str)
        X_new[col] = np.where(X_new[col].isin(le.classes_), X_new[col], le.classes_[0])
        X_new[col] = le.transform(X_new[col])

    # Scale numeric columns
    X_new[numeric_cols] = scaler.transform(X_new[numeric_cols])

    # Reorder columns
    X_new = X_new[feature_order]

    # Predict probability
    prob = model.predict_proba(X_new)[0, 1]
    label = "High Risk" if prob >= optimal_threshold else "Low Risk"

    return label, prob

# ============================
# Streamlit UI
# ============================
st.set_page_config(page_title="Depression Risk Prediction App", layout="centered")
st.title("🧠 Student Depression Risk Prediction")
st.write("Fill in the details to predict risk level:")

# ----------------------------
# Input Fields
# ----------------------------
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", min_value=10, max_value=60, value=20)
city = st.text_input("City (any text allowed)", value="Delhi")
profession = st.selectbox("Profession", ["Student", "Employee", "Unemployed", "Other"])
academic_pressure = st.slider("Academic Pressure", 1, 5, 3)
work_pressure = st.slider("Work Pressure", 0, 5, 1)
cgpa = st.slider("CGPA", 0.0, 10.0, 7.5)
study_satisfaction = st.slider("Study Satisfaction", 0, 5, 3)
job_satisfaction = st.slider("Job Satisfaction", 0, 5, 3)
sleep_hours = st.slider("Sleep Hours per day", 4.0, 10.0, 6.0)
dietary_habits = st.selectbox("Dietary Habits", ["Healthy", "Moderate", "Unhealthy", "Others"])
degree = st.selectbox("Degree", ["Bachelor", "Master", "PhD", "High School"])
suicide = st.selectbox("Ever had suicidal thoughts?", ["Yes", "No"])
work_study_hours = st.slider("Work/Study Hours", 0, 15, 5)
financial_stress = st.slider("Financial Stress (1=Low, 5=High)", 1, 5, 3)
family_history = st.selectbox("Family history of mental illness?", ["Yes", "No"])

# Dictionary for prediction
input_data = {
    "gender": gender,
    "age": age,
    "city": city,
    "profession": profession,
    "academic_pressure": academic_pressure,
    "work_pressure": work_pressure,
    "cgpa": cgpa,
    "study_satisfaction": study_satisfaction,
    "job_satisfaction": job_satisfaction,
    "sleep_hours": sleep_hours,
    "dietary_habits": dietary_habits,
    "degree": degree,
    "have_you_ever_had_suicidal_thoughts_": suicide,
    "work_study_hours": work_study_hours,
    "financial_stress": financial_stress,
    "family_history_of_mental_illness": family_history
}

# Predict Button
if st.button("Predict Risk"):
    label, prob = predict(input_data)
    st.subheader(f"Prediction: {label}")
    st.write(f"Probability: **{prob:.3f}**")
    
    if label == "High Risk":
        st.error("⚠️ Student is at HIGH RISK of depression. Counseling recommended.")
    else:
        st.success("🟢 Low risk of depression.")
