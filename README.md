# 🏦 Loan Approval Prediction: Machine Learning Classification

A machine learning project that predicts whether a **loan application will be approved or rejected** based on the applicant's details, such as income, loan amount, credit history, education, and property area. It covers the full ML workflow (**data cleaning → EDA → encoding → scaling → training → evaluation**) using **Logistic Regression**, and includes an interactive **Streamlit** web app for making predictions.

> 📝 Fill in the applicant's details → 🤖 The model predicts → ✅ **APPROVED** or ❌ **REJECTED**, with the approval probability

---

## ✨ Features

- 🧹 **Data cleaning**: removes duplicates and fills missing values (median for numbers, mode for categories)
- 📊 **Exploratory Data Analysis (EDA)**: charts of the loan status, income, loan amount, credit history, and correlations
- 🔢 **Categorical encoding**: converts text columns (Gender, Married, Education, and so on) into numbers
- 📏 **Feature scaling** with `StandardScaler`
- 🤖 **Logistic Regression** classifier
- 📈 **Evaluation metrics**: accuracy, precision, recall, F1 score, classification report, and confusion matrix
- 💾 **Saved model and scaler** in one file (`loan_approval_model.pkl`)
- 🌐 **Streamlit web app** for real-time predictions with the approval probability

---

## 🏗️ ML Workflow

```
Dataset.csv
    │
    ▼
🧹 Data Cleaning ──► Remove duplicates · Fill missing values
    │
    ▼
📊 EDA ──► Loan status · Income · Loan amount · Credit history · Correlation heatmap
    │
    ▼
🔢 Encoding ──► Text categories → numbers
    │
    ▼
✂️ Train/Test Split (80/20, stratified)
    │
    ▼
📏 StandardScaler
    │
    ▼
🤖 Logistic Regression ──► 📈 Evaluate ──► 💾 loan_approval_model.pkl
                                                      │
                                                      ▼
                                             🌐 Streamlit App (app.py)
```

---

## 📊 Dataset

`Dataset.csv` contains loan application records with these columns:

| Column | Description | Type |
|--------|-------------|------|
| `Loan_ID` | Unique loan ID (not used for training) | Text |
| `Gender` | Male / Female | Category |
| `Married` | Yes / No | Category |
| `Dependents` | 0, 1, 2, 3+ | Category |
| `Education` | Graduate / Not Graduate | Category |
| `Self_Employed` | Yes / No | Category |
| `ApplicantIncome` | Applicant's income | Number |
| `CoapplicantIncome` | Co-applicant's income | Number |
| `LoanAmount` | Loan amount (in thousands) | Number |
| `Loan_Amount_Term` | Loan term in months | Number |
| `Credit_History` | 1 = meets credit guidelines, 0 = does not | Number |
| `Property_Area` | Urban / Semiurban / Rural | Category |
| `Loan_Status` | **Target**: Y = Approved, N = Rejected | Category |

### 🔢 Encoding Used

| Column | Encoding |
|--------|----------|
| Gender | Male → 1, Female → 0 |
| Married | Yes → 1, No → 0 |
| Education | Graduate → 1, Not Graduate → 0 |
| Self_Employed | Yes → 1, No → 0 |
| Property_Area | Urban → 2, Semiurban → 1, Rural → 0 |
| Dependents | "3+" → 3 |
| Loan_Status | Y → 1, N → 0 |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| [Python](https://www.python.org/) | Programming language |
| [pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) | Data handling |
| [Matplotlib](https://matplotlib.org/) & [Seaborn](https://seaborn.pydata.org/) | Data visualization |
| [scikit-learn](https://scikit-learn.org/) | Scaling, Logistic Regression, and metrics |
| [Streamlit](https://streamlit.io/) | Web interface |

---

## 📁 Project Structure

```
ML-Loan-Approval-Prediction/
├── main.py                    # Full ML pipeline: clean → EDA → train → evaluate → save
├── app.py                     # Streamlit prediction app
├── Dataset.csv                # Loan application dataset
├── loan_approval_model.pkl    # Saved model and scaler (created by main.py)
└── requirements.txt           # Python dependencies
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/ML-Loan-Approval-Prediction.git
cd ML-Loan-Approval-Prediction
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

A trained model is already included, so you can start predicting right away:

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**.

---

## 🏋️ Training the Model

To run the full pipeline and retrain the model:

```bash
python main.py
```

This will:

1. Load and inspect the dataset
2. Remove duplicates and fill missing values
3. Show EDA charts (close each chart window to continue)
4. Encode the categories and scale the features
5. Train the Logistic Regression model
6. Print the accuracy, precision, recall, F1 score, classification report, and confusion matrix
7. Test a sample loan application
8. Save the model and scaler to `loan_approval_model.pkl`

---

## 💡 Using the App

Enter the applicant's details:

| Field | Example |
|-------|---------|
| Gender | Male |
| Married | Yes |
| Number of Dependents | 0 |
| Education | Graduate |
| Self Employed | No |
| Applicant Income | 5000 |
| Coapplicant Income | 2000 |
| Loan Amount (₹) | 150000 |
| Loan Amount Term (Months) | 360 |
| Credit History | 1 |
| Property Area | Urban |

Click **Predict Loan Status** to see **APPROVED** or **REJECTED**, along with the approval probability.

> ℹ️ The app converts the loan amount you enter into thousands (for example, ₹1,50,000 → 150) to match the dataset's format.

---

## ⚠️ Limitations

- The included `Dataset.csv` is a **small sample** (10 records), so the test set has only 2 records. The evaluation scores are **not meaningful** with this little data.
- Every record in the sample has `Credit_History = 1`, so the model can't learn how credit history affects approval.
- For a more realistic model, use the full Loan Prediction dataset from Kaggle (614 records) with the same columns. Replace `Dataset.csv` and run `python main.py` again.
- This is an **educational project** and should not be used for real lending decisions.

---

## 🔮 Ideas for Improvement

- Train on the full dataset
- Compare more models (Decision Tree, Random Forest, XGBoost)
- Use one-hot encoding for `Property_Area` instead of label encoding
- Add cross-validation and hyperparameter tuning
- Show feature importance in the app
- Save the EDA charts as images instead of only displaying them

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to fork the repo and open a pull request.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

⭐ If this project helped you learn machine learning, give it a star!
