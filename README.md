
# Bank Customer Churn Prediction

A simple machine learning project focused on predicting customer churn in a bank using
logistic regression and structured tabular data.

The project demonstrates a complete ML workflow:
data analysis, feature engineering, handling class imbalance, and model evaluation.

---

## 📊 Problem Description

Customer churn prediction is a common business problem where the goal is to identify
customers who are likely to leave a service.

In this project, we predict whether a bank customer will churn (`Exited = 1`)
based on demographic, financial, and behavioral features.

---

## 📁 Project Structure
- `notebooks/` — exploratory data analysis (EDA) and feature engineering  
- `src/` — model training and evaluation script  
- `data/` — dataset  

---

## 🧠 Exploratory Data Analysis

The EDA is performed in the Jupyter notebook and includes:
- target variable distribution analysis
- churn rate by gender and geography
- correlation analysis
- scatter matrix visualizations
- feature engineering insights

Key findings:
- the target variable is **highly imbalanced**
- age, activity level, and balance are strong churn indicators
- customers from Germany churn more frequently

---

## 🧩 Feature Engineering

The following transformations were applied:
- creation of a `Zero_Balance` indicator
- log transformation of account balance
- one-hot encoding of categorical features
- separation of numeric and binary features

---

## ⚖️ Handling Class Imbalance

The dataset contains a significantly smaller proportion of churned customers.

To address this:
- **class-weighted logistic regression** was used (`class_weight='balanced'`)
- the model prioritizes **higher recall for the churn class**
- lower precision is accepted as a trade-off

This approach aligns with real-world business goals, where missing a potential churner
is usually more costly than incorrectly flagging a loyal customer.

---

## 🤖 Model

- Algorithm: **Logistic Regression**
- Feature scaling: `StandardScaler`
- Pipeline-based implementation using `scikit-learn`

---

## 📈 Evaluation Metrics

The model is evaluated using:
- Accuracy
- ROC-AUC
- Precision, Recall, and F1-score

ROC-AUC is used as a key metric due to class imbalance.

---

## 🚀 How to Run

Install dependencies:

bash
pip install -r requirements.txt


Run the training script:

bash
python src/train_model.py


---

## 🛠 Technologies Used

* Python
* pandas
* numpy
* matplotlib
* scikit-learn

---

## 📌 Notes

This project is intended for educational and portfolio purposes.
The focus is on clarity, interpretability, and a clean ML workflow rather than
maximum predictive performance.

