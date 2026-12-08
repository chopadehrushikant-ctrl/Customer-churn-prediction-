# ChurnGuard

**Find the customers who are about to leave, understand why, and reach them in time.**

ChurnGuard is a churn early-warning system for telecom companies. It scores every customer on a 0 to 100% risk scale, explains each score in plain terms, and drafts a personalised retention message for the ones who need it.

We built it as our final year major project in the Department of Artificial Intelligence at G H Raisoni College of Engineering and Management, Jalgaon (2026-27).

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-0E7C86)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.839-2F7D5A)

**Live demo:** https://churn-prediction-pranav.streamlit.app/

<!--
Add screenshots after you take them, then remove this comment markers:

![Assess a customer](docs/screenshots/assess.png)
![Portfolio view](docs/screenshots/portfolio.png)
-->

---

## Why we built this

Winning back a customer who has already left costs far more than keeping one who is still undecided. The problem is knowing who is undecided. Most retention teams either contact everyone, which wastes money and annoys loyal customers, or wait for cancellations, which is too late.

We wanted a tool that answers three questions an agent or manager would actually ask:

1. Who is most likely to leave?
2. Why does the model think so?
3. What should we say to them?

---

## What it does

| Capability | How it works |
|---|---|
| Churn scoring | An XGBoost model gives each customer a risk score from 0 to 100%. |
| Risk levels | Low below 40%, Medium from 40% to 70%, High at 70% and above. |
| Explanations | SHAP shows which factors push a customer's risk up or down. |
| Retention messages | Gemini writes an email and an SMS using an approved offer list. If Gemini is unavailable, a built-in template is used instead. |
| Bulk scoring | Upload a CSV, rank every customer by risk and download the results. |
| Live feed | A simulator creates new customers, scores them and saves each prediction. |
| History | Predictions are stored in SQLite and shown with a trend chart. |
| Portfolio view | Revenue at risk, risk mix by contract and a queue of the highest-risk customers. |
| PDF report | One-click executive report with an AI-written summary. |

---

## How it fits together

```mermaid
flowchart LR
    A[Customer details<br/>form or CSV] --> B[Preprocessing<br/>encode + scale]
    B --> C[XGBoost model]
    C --> D[Risk score and level]
    C --> E[SHAP explanation]
    D --> F[(SQLite history)]
    E --> G[Gemini retention message]
    F --> H[Portfolio view and PDF report]
```

The model is trained offline in the notebooks. The app only loads the saved model, scaler, column list and cut-off, so scoring is fast and does not retrain anything.

---

## Results

**Data:** Telco Customer Churn, 7,043 customers and 21 columns (7,032 after cleaning). We used an 80/20 split: 5,625 customers for training and 1,407 for testing.

Test results at the default 0.5 cut-off:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.726 | 0.490 | 0.794 | 0.606 | 0.835 |
| Random Forest | 0.738 | 0.505 | 0.802 | 0.620 | 0.838 |
| **XGBoost** | 0.730 | 0.495 | 0.802 | 0.612 | **0.839** |

The three models are close. We chose XGBoost because it had the best ROC-AUC, it pairs well with SHAP's tree explainer, and tuning it with 5-fold cross-validation raised ROC-AUC to 0.841.

### Why the high-risk cut-off is 0.7

At 0.5 the model catches about 80% of churners, but fewer than half of the customers it flags actually leave. A retention team cannot contact that many people, and every false alarm costs an offer or a phone call.

After studying the precision and recall trade-off, we set the high-risk cut-off at **0.7**:

| Cut-off | Accuracy | Precision | Recall |
|---|---|---|---|
| 0.5 | 0.730 | 0.495 | 0.802 |
| 0.7 | 0.797 | 0.626 | 0.583 |

This gives a shorter, more reliable priority list. Customers between 40% and 70% are marked Medium so they stay visible without triggering an offer.

---

## The dashboard

| Page | Use it to |
|---|---|
| Assess a customer | Enter one customer and get the score, a risk meter, SHAP reasons, suggested actions and a Gemini email and SMS. |
| Score a file | Upload a CSV, rank customers by risk, download the results or save them to history. |
| Live feed | Run the simulator and watch predictions arrive, with history and a rolling trend. |
| Portfolio | See revenue at risk, risk by contract, the high-risk queue and the PDF report. |
| Model performance | Compare the models and view the top 10 churn factors. |
| About | Read a short summary of the project and its settings. |

To try bulk scoring, upload `data/sample_customers.csv` on the **Score a file** page.

---

## Run it locally

1. Clone the repository and open the folder.

2. Create and activate a virtual environment.
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # macOS / Linux
   ```

3. Install the dependencies.
   ```bash
   pip install -r requirements.txt
   ```

4. *(Optional)* Add a Gemini key. Get a free one from Google AI Studio and save it in a `.env` file in the project root:
   ```
   GEMINI_API_KEY=your-key-here
   ```
   `.env` is in `.gitignore`, so the key is never uploaded. Without a key the app still works and uses the template message.

5. Start the app.
   ```bash
   streamlit run app.py
   ```
   It opens at http://localhost:8501.

---

## Project structure

```
customer-churn-prediction/
├── app.py                      # Streamlit dashboard
├── requirements.txt
├── .streamlit/config.toml      # Theme settings
├── data/                       # telco_churn.csv, telco_clean.csv, sample_customers.csv
├── notebooks/
│   ├── 01_eda.ipynb            # Cleaning and exploratory analysis
│   └── 02_model_building.ipynb # Preprocessing, training, evaluation, tuning, SHAP
├── models/                     # best_model.pkl, scaler.pkl, columns.pkl, threshold.pkl,
│                               # model_comparison.csv and the other trained models
└── src/
    ├── explain.py              # SHAP explanation for one customer
    ├── retention.py            # Gemini email/SMS and executive summary, with fallback
    ├── database.py             # SQLite save, load and clear history
    ├── simulator.py            # Synthetic incoming customers
    └── report.py               # PDF audit report
```

---

## Tech stack

Python 3.13, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Plotly, Matplotlib, Streamlit, SQLite, Google Gemini API (`google-genai`), fpdf2, Git and GitHub.

---

## Deployment

The app runs on Streamlit Community Cloud. To deploy your own copy, add the key under **Settings > Secrets**:

```toml
GEMINI_API_KEY = "your-key"
```

Two things to know:

- **History resets on the free tier.** The SQLite file is wiped whenever the app restarts. For a demo with permanent history, run it on a laptop.
- **Gemini model names change.** If the message source shows "Built-in template" even with a valid key, check the `MODEL` name in `src/retention.py`.

---

## Limitations

- The model is trained on one public dataset. It has not been tested on a real operator's data, so scores should be treated as a decision aid, not a verdict.
- At the 0.7 cut-off, recall is 0.583, so some customers who will leave are not marked High. Lowering the cut-off catches more of them at the cost of more false alarms.
- The live feed uses synthetic customers to demonstrate the pipeline. It is not connected to a real billing system.
- Suggested actions are rule-based and the generated messages draw on a fixed offer list, so a person should review them before sending.

## Ideas for next steps

- Retrain on a schedule and track drift in the score distribution.
- Replace the rule-based actions with a model that learns which offers actually retained customers.
- Move prediction history to a hosted database so it survives restarts.
- Add a feedback button so agents can record whether an offer worked.

---

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) by BlastChar on Kaggle (IBM sample data). The dataset belongs to its original publisher.

## Team

| Name | 
|---|
| Hrushikant Shripad Chopade |


**Head of Department:** Prof. Swati Patil
**Department:** Artificial Intelligence, G H Raisoni College of Engineering and Management, Jalgaon

## License and use

Academic project for educational use.
