"""Train the missed-appointment model and save it to model.joblib."""

import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---- Column settings ----
DATA_PATH = "visits.csv"
TARGET = "missed"
NUMERIC = ["age", "distance_km", "monthly_income", "days_waited", "prev_missed"]
CATEGORICAL = ["sex", "ward", "transport", "has_phone", "sms_reminder"]
# --------------------------------------------------------------

df = pd.read_csv(DATA_PATH)
X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])
cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="ignore"))])
prep = ColumnTransformer([("num", num_pipe, NUMERIC), ("cat", cat_pipe, CATEGORICAL)])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])

model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
metrics = {
    "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
    "recall": round(float(recall_score(y_test, model.predict(X_test))), 3),
    "n_train": int(len(X_train)),
}
print(metrics)

joblib.dump(model, "model.joblib")
with open("metrics.json", "w") as f:
    json.dump(metrics, f)
# Reference stats, used later for drift checks
X_train[NUMERIC].describe().to_json("train_stats.json")
print("Saved model.joblib")