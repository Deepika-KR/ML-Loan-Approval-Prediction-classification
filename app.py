import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# Load trained model
# -----------------------------

with open(
    "loan_approval_model.pkl",
    "rb"
) as file:

    saved_model = pickle.load(file)


model = saved_model["model"]

scaler = saved_model["scaler"]

# -----------------------------
# Streamlit Page Configuration
# -----------------------------

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# -----------------------------
# Title
# -----------------------------

st.title("🏦 Loan Approval Prediction")

st.write(
    "Enter the loan applicant details below "
    "to predict the loan approval status."
)

# -----------------------------
# Input Fields
# -----------------------------

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

married = st.selectbox(
    "Married",
    ["Yes", "No"]
)


dependents = st.selectbox(
    "Number of Dependents",
    ["0", "1", "2", "3+"]
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)


self_employed = st.selectbox(
    "Self Employed",
    ["Yes", "No"]
)

applicant_income = st.number_input(
    "Applicant Income",
    min_value=0,
    max_value=1000000,
    value=50000,
    step=1000
)

coapplicant_income = st.number_input(
    "Coapplicant Income",
    min_value=0,
    max_value=1000000,
    value=0,
    step=1000
)

loan_amount = st.number_input(
    "Loan Amount (₹)",
    min_value=0,
    max_value=10000000,
    value=200000,
    step=5000
)

loan_amount_term = st.number_input(
    "Loan Amount Term (Months)",
    min_value=12,
    max_value=480,
    value=360,
    step=12
)

credit_history = st.selectbox(
    "Credit History",
    [1, 0]
)

property_area = st.selectbox(
    "Property Area",
    ["Urban", "Semiurban", "Rural"]
)

# -----------------------------
# Prediction Button
# -----------------------------

if st.button("Predict Loan Status"):

    # -------------------------
    # Convert input values
    # -------------------------

    if gender == "Male":
        gender_value = 1
    else:
        gender_value = 0


    if married == "Yes":
        married_value = 1
    else:
        married_value = 0


    if education == "Graduate":
        education_value = 1
    else:
        education_value = 0


    if self_employed == "Yes":
        self_employed_value = 1
    else:
        self_employed_value = 0


    if dependents == "3+":
        dependents_value = 3
    else:
        dependents_value = int(
            dependents
        )


    if property_area == "Urban":

        property_area_value = 2

    elif property_area == "Semiurban":

        property_area_value = 1

    else:

        property_area_value = 0

    # -------------------------
    # Convert Loan Amount
    # -------------------------
    #
    # Dataset stores LoanAmount
    # approximately in thousands.
    #
    # Example:
    # ₹2,00,000 = 200
    #

    loan_amount_value = (
        loan_amount / 1000
    )


    # -----------------------------
    # Create DataFrame
    # -----------------------------

    new_loan = pd.DataFrame({

        "Gender": [gender_value],
        "Married": [married_value],
        "Dependents": [dependents_value],
        "Education": [education_value],
        "Self_Employed": [
            self_employed_value
        ],

        "ApplicantIncome": [
            applicant_income
        ],

        "CoapplicantIncome": [
            coapplicant_income
        ],

        "LoanAmount": [
            loan_amount_value
        ],

        "Loan_Amount_Term": [
            loan_amount_term
        ],

        "Credit_History": [
            credit_history
        ],

        "Property_Area": [
            property_area_value
        ]
    })


    # -----------------------------
    # Make Prediction
    # -----------------------------

    new_loan_scaled = scaler.transform(
        new_loan
    )

    predicted_status = model.predict(
        new_loan_scaled
    )


    # -----------------------------
    # Display Result
    # -----------------------------

    if predicted_status[0] == 1:

        st.success(
            "✅ Loan Status: APPROVED"
        )

    else:

        st.error(
            "❌ Loan Status: REJECTED"
        )


    # -----------------------------
    # Prediction Probability
    # -----------------------------

    prediction_probability = (
        model.predict_proba(
            new_loan
        )
    )


    approval_probability = (
        prediction_probability[0][1]
    )


    st.info(
        f"Loan Approval Probability: "
        f"{approval_probability:.2%}"
    )


# -----------------------------
# Footer
# -----------------------------

st.markdown("---")

st.write(
    "Machine Learning Model: Logistic Regression"
)