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
[Name of dataset](link). Download it and place it in `data/`.

## Results
| Model | Precision | Recall | PR-AUC |Frauds Caught |
|---|---|---|---| --- |

| Logistic regression | 62.3% | 47.0% | 49.4% | 756 |
| XGBoost | TBD | TBD | TBD | TBD |

### Models:
**Logistic Regression:** A simpler ML model to compare results against XGBoost
- trained by minimizing log-loss, which penalizes confident wrong predictions, so it learns useful fraud probabilities rather than just yes/no labels

**XGBoost:** A tree-based model that can capture more complex fraud patterns.
- trained by building many small decision trees one after another, with each new tree correcting the mistakes left by the ones before it.

### Metrics:
**Precision:** Of the transactions flagged as fraud, the share that really were fraud.
**Recall:** Of all the actual fraud, the share the model caught.
**PR-AUC:** How well the model balances precision and recall across all thresholds (higher is better).

## Development Process:
**01_Exploring-Data:** ran exploratory analysis on the dataset using pandas

**02_first_model:** My first model is a logistic regression that predicts the probability of fraud from three features: transaction amount, whether it happened at night, and purchase category. I evaluate it with PR-AUC (precision-recall area under the curve) because fraud is rare.
