
"""Compare new data to training data."""
import json, sys
import pandas as pd

NUMERIC = ["age", "distance_km", "monthly_income", "days_waited", "prev_missed"]
LIMIT = 0.5

train = pd.read_json("train_stats.json")
new = pd.read_csv(sys.argv[1])

for col in NUMERIC:
    mean_t, std_t = train.loc["mean", col], train.loc["std", col]
    shift = abs(new[col].mean() - mean_t) / std_t
    print(f"{col:12s} shift={shift:.2f} {'DRIFT' if shift > LIMIT else 'ok'}")
