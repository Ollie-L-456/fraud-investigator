# fraud-investigator
 **Overview:** A fraud investigation assistant that pairs a supervised machine learning detector with an AI assistant. The detector scores each transaction for fraud risk and flags the riskiest. The assistant then explains why each was flagged, using account history and key risk factors, so investigators can make faster, better-informed decisions.
 
## Features:
- Scores transactions by fraud risk
- Ranks flagged transactions for review
- Explains the main factors behind each score
- Leaves the final decision to a human investigator

## How It Works:
Transactions → Features → Detector → Flagged alerts → AI assistant → Investigator
- The **Investigator** is a human that makes the final decision on whether a Transactions is fraudulant

## Tech Stack
- **Data:** pandas
- **Model:** scikit-learn, XGBoost
- **Explanations:** SHAP
- **Interface:** Streamlit

## Dataset
This project uses the [Credit Card Transactions Fraud Detection Dataset (https://www.kaggle.com/datasets/kartik2112/fraud-detection) from Kaggle. It contains **simulated** credit card transactions, so no real customer data is used.

## Results
| Model | Precision | Recall | PR-AUC |Frauds Caught |
|---|---|---|---| --- |
| Logistic regression | 62.3% | 47.0% | 0.494 | 756 |
| XGBoost | 91.8% | 69.3% | 0.870 | 1113 |

### Chosen Threshold

I chose the threshold with the lowest total cost, meaning missed fraud plus
review costs, assuming each review costs $25.

| Final model | Threshold | Alerts | Precision | Recall | Frauds caught |
|---|---|---|---|---|---|
| XGBoost | 0.04 | 3,291 | 45.0% | 92.1% | 1,480 of 1,607 |

Precision is lower than in the comparison above because the model flags more
transactions. Missing a fraud usually costs far more than reviewing a
legitimate purchase, so the extra alerts are worth it.

### Models:
**Logistic Regression:** A simpler ML model to compare results against XGBoost
- trained by minimizing log-loss, which penalizes confident wrong predictions, so it learns useful fraud probabilities rather than just yes/no labels

**XGBoost:** A tree-based model that can capture more complex fraud patterns.
- trained by building many small decision trees one after another, with each new tree correcting the mistakes left by the ones before it.

### Metrics:
**Precision:** Of the transactions flagged as fraud, the share that really were fraud.
**Recall:** Of all the actual fraud, the share the model caught.
**PR-AUC:** How well the model balances precision and recall across all thresholds (higher is better).

### Why XGBoost Performed Better:
XGBoost raised PR-AUC from 0.494 to 0.870 and caught 1,113 frauds, compared
with 756 for logistic regression, using the same 1,213 alerts. False alarms
fell from 457 to 100.

Because the nature of fraud depends on a number of features and rises and falls across different ranges. As well as the fact that fraudulent transactions are far more infrequent than valid ones. Logistic regression struggles to assign a weight for each feature. Where as XGBoost builds decision trees one after another: thus allowing it to learn the different combinations of different features that typically result in fraud. An example being a large number of purchases one night all in a category with high resale value would be an obvious indication of potential fraud to humans (and XGBoost) but logistic regression struggles to come to that conclusion.

That said, the data is simulated, and its fraud patterns are probably cleaner than ones in real life, so the model would likely have a lower performance in real life. 

### Final Test Results

After fixing the model and threshold, I retrained on all of `fraudTrain.csv`
and scored `fraudTest.csv` once.

| Transactions | PR-AUC | Precision | Recall | Alerts | Frauds caught |
|---|---|---|---|---|---|
| 555,719 | 0.824 | 34.8% | 91.2% | 5,631 | 1,957 of 2,145 |

Recall held up at 91.2%, compared with 92.1% on validation. Precision fell
from 45.0% to 34.8%, mainly because fraud was rarer in the test period (0.39%
of transactions, compared with 0.59%). The share of legitimate transactions
wrongly flagged stayed at about 0.67%, so the model itself behaved
consistently.

## Development Process:
**01_Exploring-Data:** ran exploratory analysis on the dataset using pandas. Only 0.58% of transactions are fraud, so accuracy is misleading: flagging nothing would score 99.4%. I used precision, recall and PR-AUC instead.

**02_first_model:** My first model is a logistic regression that predicts the probability of fraud from three features: transaction amount, whether it happened at night, and purchase category. I evaluate it with PR-AUC (precision-recall area under the curve) because fraud is rare.

**03_NewModel:** I added customer history, such as how an amount compares with that customer's past average, using only earlier transactions to avoid leakage. I tested distance from home but dropped it because it was nearly identical for fraud and legitimate purchases.

**04_xgBoost:** I used the features from my latest (most successful) logistic regression model but implemented them in the tree-based XGBoost model. This performed better since it rebuilds decision trees (each one correcting the last), allowing the model to better understand how combinations of features can detect fraud.
