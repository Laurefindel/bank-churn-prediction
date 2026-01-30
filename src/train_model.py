import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report
)

# Load data
data = pd.read_csv("../data/Churn_Modelling.csv")

# Feature engineering
data['Zero_Balance'] = (data['Balance'] == 0).astype(int)
data['Balance_log'] = np.log1p(data['Balance'])

data = pd.get_dummies(
    data,
    columns=['Geography', 'Gender'],
    drop_first=True
)

# Feature selection
numeric_features = [
    'Age',
    'Balance_log',
    'CreditScore',
    'Tenure',
    'NumOfProducts'
]

binary_features = [
    'Zero_Balance',
    'Geography_Germany',
    'Geography_Spain',
    'Gender_Male',
    'IsActiveMember',
    'HasCrCard'
]

X = data[numeric_features + binary_features]
y = data['Exited']

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('bin', 'passthrough', binary_features)
    ]
)

model = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        ))
    ]
)

# Training
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))
print("\nClassification report:")
print(classification_report(y_test, y_pred))
