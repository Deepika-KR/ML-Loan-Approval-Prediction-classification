import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import StandardScaler

# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv("Dataset.csv")

print(df)
print("-------------------------------------------------")
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.info())
print(df.describe())

# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("-------------------------------------------------")
print("Missing Values:")
print(df.isnull().sum())

# ============================================================
# CHECK DUPLICATE RECORDS
# ============================================================
print("-------------------------------------------------")
print("Duplicate Records:")
print(df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()
print("Data after removing duplicates:")
print(df)

# ============================================================
# HANDLE MISSING VALUES
# ============================================================
# Numerical columns
numerical_columns = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

for column in numerical_columns:

    if column in df.columns:

        df[column] = df[column].fillna(
            df[column].median()
        )

# Categorical columns

categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]

for column in categorical_columns:

    if column in df.columns:

        df[column] = df[column].fillna(
            df[column].mode()[0]
        )

print("-------------------------------------------------")
print("Missing values after handling:")
print(df.isnull().sum())

# ============================================================
# EDA - LOAN STATUS DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    x=df["Loan_Status"]
)

plt.xlabel("Loan Status")
plt.ylabel("Count")
plt.title("Loan Approval Status Distribution")
plt.show()

# ============================================================
# EDA - APPLICANT INCOME
# ============================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["ApplicantIncome"],
    kde=True
)

plt.xlabel("Applicant Income")
plt.ylabel("Frequency")
plt.title("Applicant Income Distribution")
plt.show()

# ============================================================
# EDA - LOAN AMOUNT
# ============================================================

plt.figure(figsize=(8, 5))
sns.histplot(
    df["LoanAmount"],
    kde=True
)

plt.xlabel("Loan Amount")
plt.ylabel("Frequency")
plt.title("Loan Amount Distribution")
plt.show()

# ============================================================
# CREDIT HISTORY VS LOAN STATUS
# ============================================================

plt.figure(figsize=(8, 5))
sns.countplot(
    x=df["Credit_History"],
    hue=df["Loan_Status"]
)

plt.xlabel("Credit History")
plt.ylabel("Count")
plt.title("Credit History vs Loan Status")
plt.show()

# ============================================================
# CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(10, 7))

numerical_df = df.select_dtypes(
    include=np.number
)

sns.heatmap(
    numerical_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title(
    "Correlation Heatmap"
)

plt.show()

# ============================================================
# CONVERT CATEGORICAL DATA INTO NUMERICAL DATA
# ============================================================

# Gender

df["Gender"] = df["Gender"].map({
    "Male": 1,
    "Female": 0
})


# Married

df["Married"] = df["Married"].map({
    "Yes": 1,
    "No": 0
})


# Education

df["Education"] = df["Education"].map({
    "Graduate": 1,
    "Not Graduate": 0
})


# Self Employed

df["Self_Employed"] = df["Self_Employed"].map({
    "Yes": 1,
    "No": 0
})


# Property Area

df["Property_Area"] = df["Property_Area"].map({
    "Urban": 2,
    "Semiurban": 1,
    "Rural": 0
})


# Dependents

df["Dependents"] = (
    df["Dependents"]
    .astype(str)
    .replace("3+", "3")
    .astype(int)
)


# Loan Status - Target

df["Loan_Status"] = df["Loan_Status"].map({
    "Y": 1,
    "N": 0
})


print("-------------------------------------------------")
print("Dataset after encoding:")
print(df.head())

# ============================================================
# DEFINE INDEPENDENT AND DEPENDENT VARIABLES
# ============================================================

# x = input
# y = output

x = df[
    [
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self_Employed",
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
        "Property_Area"
    ]
]


y = df["Loan_Status"]


print("-------------------------------------------------")
print("X:")
print(x.head())
print("-------------------------------------------------")
print("Y:")
print(y.head())

# ============================================================
# SPLIT DATASET - 80/20
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    x,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================================
# FEATURE SCALING
# ============================================================

scaler = StandardScaler()

x_train = scaler.fit_transform(X_train)

x_test = scaler.transform(X_test)


# ============================================================
# CHECK TRAIN AND TEST DATAFRAME SHAPES
# ============================================================

print("-------------------------------------------------")

print("X_Train:", x_train.shape)
print("X_Test:", x_test.shape)
print("Y_Train:", y_train.shape)
print("Y_Test:", y_test.shape)

# ============================================================
# CHECK TRAIN AND TEST DATAFRAME SHAPES
# ============================================================

print("-------------------------------------------------")
print("X_Train:", x_train.shape)
print("X_Test:", x_test.shape)
print("Y_Train:", y_train.shape)
print("Y_Test:", y_test.shape)

# ============================================================
# CREATE MODEL
# ============================================================

model = LogisticRegression(
    max_iter=1000
)

# ============================================================
# MODEL TRAINING
# ============================================================

model.fit(
    x_train,
    y_train
)

print("-------------------------------------------------")
print("Model Training Completed")

# ============================================================
# MAKE PREDICTIONS
# ============================================================

y_predict = model.predict(
    x_test
)
print("-------------------------------------------------")
print("Actual Class Distribution:")
print(y_test.value_counts())

print("-------------------------------------------------")
print("Predicted Class Distribution:")
print(
    pd.Series(y_predict).value_counts()
)

# ============================================================
# ACTUAL VS PREDICTED
# ============================================================

result_df = pd.DataFrame({

    "Actual Loan Status":
        y_test,

    "Predicted Loan Status":
        y_predict

})

print("-------------------------------------------------")
print("Actual vs Predicted:")
print(result_df)

# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_predict
)

print("-------------------------------------------------")
print(
    "Accuracy:",
    accuracy
)

# ============================================================
# PRECISION
# ============================================================

precision = precision_score(
    y_test,
    y_predict,
    zero_division=0
)

print(
    "Precision:",
    precision
)

# ============================================================
# RECALL
# ============================================================

recall = recall_score(
    y_test,
    y_predict,
    zero_division=0
)

print(
    "Recall:",
    recall
)

# ============================================================
# F1 SCORE
# ============================================================

f1 = f1_score(
    y_test,
    y_predict,
    zero_division=0
)

print(
    "F1 Score:",
    f1
)

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("-------------------------------------------------")
print("Classification Report:")
print(
    classification_report(
        y_test,
        y_predict,
        labels=[0, 1],
        target_names=["Rejected", "Approved"],
        zero_division=0
    )
)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_predict,
    labels=[0, 1]
)

print("-------------------------------------------------")
print("Confusion Matrix:")
print(cm)

# ============================================================
# CONFUSION MATRIX VISUALIZATION
# ============================================================

plt.figure(
    figsize=(7, 5)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Rejected",
        "Approved"
    ],
    yticklabels=[
        "Rejected",
        "Approved"
    ]
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.title(
    "Loan Approval Confusion Matrix"
)

plt.show()

# ============================================================
# TEST WITH NEW LOAN APPLICATION
# ============================================================

new_loan = pd.DataFrame({
    "Gender": [1],
    "Married": [1],
    "Dependents": [0],
    "Education": [1],
    "Self_Employed": [0],
    "ApplicantIncome": [5000],
    "CoapplicantIncome": [2000],
    "LoanAmount": [150],
    "Loan_Amount_Term": [360],
    "Credit_History": [1],
    "Property_Area": [2]
})

# ============================================================
# PREDICT NEW LOAN
# ============================================================

new_loan_scaled = scaler.transform(new_loan)

# Predict the NEW loan
new_loan_prediction = model.predict(new_loan_scaled)

# Get probability
prediction_probability = model.predict_proba(new_loan_scaled)

print("-------------------------------------------------")
print("Predicted Loan Status:")

if new_loan_prediction[0] == 1:
    print("Loan Prediction: APPROVED")
else:
    print("Loan Prediction: REJECTED")

print("-------------------------------------------------")
print("Prediction Probability:")
print(prediction_probability)

print("Approval Probability:",
      prediction_probability[0][1])

# ============================================================
# DISPLAY APPROVED / REJECTED
# ============================================================

if y_predict[0] == 1:

    print(
        "Loan Prediction: APPROVED"
    )

else:
    print(
        "Loan Prediction: REJECTED"
    )

# ============================================================
# PREDICTION PROBABILITY
# ============================================================

prediction_probability = (
    model.predict_proba(
        new_loan_scaled
    )
)

print("-------------------------------------------------")
print(
    "Prediction Probability:"
)

print(
    prediction_probability
)

print(
    "Approval Probability:",
    prediction_probability[0][1]
)

# ============================================================
# SAVE MODEL
# ============================================================

with open(
    "loan_approval_model.pkl",
    "wb"
) as file:

    pickle.dump(
        {
            "model": model,
            "scaler": scaler
        },
        file
    )

print("-------------------------------------------------")

print(
    "Model saved successfully!"
)

print(
    "File: loan_approval_model.pkl"
)