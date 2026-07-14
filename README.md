# CodeAlpha_CreditScoringModel

**Task 1: Credit Scoring Model**
Predict an individual's creditworthiness using past financial data.

## Objective
Predict whether a person is a **good** or **bad** credit risk based on financial
history features like income, debts, payment history, credit amount, employment
status, etc.

## Dataset
This project uses the **German Credit Data** (Statlog) dataset from OpenML —
a widely-used credit scoring benchmark dataset with 1,000 records and 20
financial/demographic features (checking account status, credit history,
loan purpose, credit amount, savings, employment duration, installment rate,
age, existing credits, job type, etc.), labeled as good or bad credit risk.

It's fetched automatically at runtime via `sklearn.datasets.fetch_openml`
(requires internet the first time; scikit-learn caches it locally after that).
**If you have no internet access**, the script automatically falls back to a
realistic synthetic dataset generated with the same feature themes (income,
debts, payment history) so you can still run and test the full pipeline.

## Project Structure
```
CodeAlpha_CreditScoringModel/
├── models/                # trained models get saved here
├── src/
│   ├── train.py           # full training + evaluation pipeline
│   └── predict.py         # load saved model and predict on new data
├── requirements.txt
└── README.md
```

## Setup (VS Code)
1. Open this folder in VS Code (`File > Open Folder`).
2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
3. Activate it:
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`
4. Select the venv as your interpreter (`Ctrl+Shift+P` → "Python: Select Interpreter").
5. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run
```bash
python src/train.py
```
This will:
- Load the German Credit dataset (or synthetic fallback)
- Explore the data and save a correlation heatmap
- Encode categorical features and scale numeric ones
- Train Logistic Regression, Decision Tree, Random Forest, and XGBoost
- Print Accuracy, Precision, Recall, F1-Score, and ROC-AUC for each
- Save the best-performing model to `models/best_model.pkl`

Then test a prediction:
```bash
python src/predict.py
```

## Key Features (per task brief)
- Feature engineering from financial history (encoding categorical financial
  attributes, scaling numeric ones)
- Classification algorithms: Logistic Regression, Decision Tree, Random Forest
  (+ XGBoost as a bonus stronger model)
- Model evaluation via Precision, Recall, F1-Score, ROC-AUC

## Next Steps for Submission
- [ ] Push this repo to GitHub as `CodeAlpha_CreditScoringModel`
- [ ] Add EDA plots / notebook write-up
- [ ] Record a short video explaining the project
- [ ] Post on LinkedIn tagging @CodeAlpha with the GitHub link
- [ ] Submit via the WhatsApp group submission form
