import streamlit as st
import joblib
import numpy as np



st.title("Customer Churn Prediction")

st.divider()
 
st.write("Please enter the values and click Predict to see if the customer will churn.")

st.divider()

age = st.number_input("Enter Age:", min_value=0, max_value=100, value=30)
tenure = st.number_input("Enter Tenure (in months):", min_value=0, max_value=130, value=10)
monthly_charges = st.number_input("Enter Monthly Charges:", min_value=30, max_value=150)
gender = st.selectbox("Select Gender:", options=["Female", "Male"])

st.divider()

scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

predictButton = st.button("Predict")    

if predictButton:
    gender_selected = 1 if gender == "Female" else 0

    X = [age, tenure, monthly_charges, gender_selected]

    X1 = np.array(X)

    X_array = scaler.transform(X1.reshape(1, -1))

    prediction = model.predict(X_array)[0]

    predicted = "Churn" if prediction == 1 else "Not Churn"

    st.write(f"The predicted result is: {predicted}")


else:
    st.write("Please click Predict to see the result.")


