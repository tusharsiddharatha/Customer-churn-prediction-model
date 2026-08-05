# Customer Churn Prediction System

**AI & Machine Learning Internship — Task 2**
Kinetrexa Software Private Limited
Applicant: Tushar Siddharatha | Application ID: KTS020260717723

## What this project does

Predicts whether a telecom customer is likely to **churn** (cancel their service) based on
their account details — contract type, tenure, monthly charges, internet/phone add-ons,
payment method, etc. The goal is to help a business flag at-risk customers early so it can
try to retain them.

This was built as a real, working ML pipeline (not just a template) — the model in this repo
was actually trained and evaluated on the dataset below, and the results in
`reports/model_evaluation_report.md` are real numbers from that run.

## Dataset

**Telco Customer Churn dataset** — 7,043 customers, 21 columns (20 features + churn label).

- Source: [IBM's public GitHub repo](https://github.com/IBM/telco-customer-churn-on-icp4d)
  (`data/Telco-Customer-Churn.csv`)
- This is the well-known, widely-used "Telco Customer Churn" dataset originally released by
  IBM as a sample dataset for churn analytics. It's already included in this repo at
  `data/Telco-Customer-Churn.csv`, so you don't need to download anything separately.

## Project structure

```
customer-churn-prediction/
├── data/
│   └── Telco-Customer-Churn.csv        # the dataset (from GitHub, see above)
├── notebooks/
│   └── Customer_Churn_Prediction.ipynb # full walkthrough notebook (EDA + training, already run)
├── src/
│   ├── preprocess.py                   # data loading, cleaning, encoding
│   ├── train.py                        # trains + compares models, saves the best one
│   └── predict_cli.py                  # quick terminal-based prediction tool
├── app/
│   └── app.py                          # Streamlit web app for interactive predictions
├── models/                             # saved trained model + encoders (created after training)
├── reports/
│   └── model_evaluation_report.md      # accuracy/precision/recall/F1/ROC-AUC + confusion matrices
├── requirements.txt
└── README.md
```

## How the model was built

1. **Data cleaning** — dropped `customerID` (just an identifier), fixed `TotalCharges`
   (a few rows had blank strings for brand-new customers with 0 tenure — filled with 0).
2. **EDA** — looked at churn distribution, tenure vs churn, contract type vs churn, monthly
   charges vs churn, and a correlation heatmap (see the notebook for the plots).
3. **Feature engineering** — label-encoded all categorical columns (gender, contract type,
   internet service, etc.) into numbers.
4. **Feature selection** — kept all 19 features and let Random Forest's feature importance
   show which ones actually matter (see report).
5. **Model training** — trained two classifiers and compared them:
   - Logistic Regression (baseline, interpretable)
   - Random Forest (300 trees)

   Both used `class_weight="balanced"` because only ~26.5% of customers in the data
   actually churned.
6. **Model evaluation** — accuracy, precision, recall, F1-score, ROC-AUC, and confusion
   matrices for both models — full details in `reports/model_evaluation_report.md`.
7. **Best model selected:** Random Forest (highest ROC-AUC ≈ 0.84 on the test set).
   Saved to `models/churn_model.pkl`.

**Top predictors of churn found by the model:** Contract type, tenure, TotalCharges,
MonthlyCharges, and whether the customer has Online Security / Tech Support.

## How to run this on your own PC (VS Code)

### 1. Get the project onto your machine
Copy/download this whole `customer-churn-prediction` folder to your PC, then open it in VS Code
(`File > Open Folder...`).

### 2. Set up a Python environment
Open a terminal inside VS Code (`` Ctrl+` ``) and run:

```bash
# create a virtual environment (recommended)
python -m venv venv

# activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

Make sure VS Code is using this environment: `Ctrl+Shift+P` → "Python: Select Interpreter" →
choose the `venv` one.

### 3. Train the model yourself
This is the important part — you actually train the model on your own machine so it's really
"yours", not just a downloaded file:

```bash
python src/train.py
```

This will:
- load and clean `data/Telco-Customer-Churn.csv`
- train Logistic Regression and Random Forest
- print accuracy/precision/recall/ROC-AUC for both
- save the best model into `models/churn_model.pkl`
- write a fresh `reports/model_evaluation_report.md`

It takes under a minute on a normal laptop (no GPU needed — this is tabular data, not deep learning).

### 4. Try predictions
**Option A — quick terminal test (no extra setup):**
```bash
python src/predict_cli.py
```
Type `y` to use the built-in sample customer, or `n` to enter your own values.

**Option B — web interface (recommended, looks better for demos):**
```bash
streamlit run app/app.py
```
This opens a browser tab with a form — fill in customer details and click "Predict Churn".

### 5. (Optional) Re-run the notebook
If you want to see the full EDA + training process step by step with plots:
```bash
jupyter notebook notebooks/Customer_Churn_Prediction.ipynb
```
Run all cells (`Kernel > Restart & Run All`) to reproduce everything from scratch.

## Deliverables checklist (per the task assignment)

- [x] Public GitHub Repository — push this folder to a new GitHub repo
- [x] Source code — `src/` and `app/`
- [x] Jupyter Notebook — `notebooks/Customer_Churn_Prediction.ipynb` (already executed)
- [x] Trained Machine Learning Model — `models/churn_model.pkl`
- [x] README Documentation — this file
- [x] Performance Report — `reports/model_evaluation_report.md`
- [x] Interactive Prediction Interface — `app/app.py` (Streamlit) + `src/predict_cli.py` (terminal)

## Pushing to GitHub

```bash
git init
git add .
git commit -m "Customer Churn Prediction System - Kinetrexa AI/ML Internship Task 2"
git branch -M main
git remote add origin https://github.com/<your-username>/customer-churn-prediction.git
git push -u origin main
```

> Tip: the `models/churn_model.pkl` file is a few MB — that's fine for GitHub, but if you
> retrain often, consider adding `models/` to `.gitignore` and letting anyone who clones the
> repo just run `python src/train.py` to regenerate it.

## Notes / honest limitations

- This is a classic tabular ML problem, not deep learning — Random Forest and Logistic
  Regression are the right tool here, not neural networks.
- Recall on churners is around 72% and precision around 55% — meaning the model catches most
  churners but also flags some false positives. For a real retention campaign, this trade-off
  is usually fine (the cost of contacting a customer who wasn't going to churn is much lower
  than losing one who was).
- The dataset is a well-known public sample dataset, not real company data — accuracy on your
  own company's actual data will differ.
