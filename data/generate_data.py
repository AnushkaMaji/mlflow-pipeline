import numpy as np
import pandas as pd

np.random.seed(42)
n = 5000
fraud_ratio = 0.1

n_fraud = int(n * fraud_ratio)
n_legit = n - n_fraud

def make_legit(n):
    return pd.DataFrame({
        "amount": np.random.lognormal(4, 1, n),
        "hour": np.random.randint(6, 22, n),
        "day_of_week": np.random.randint(0, 7, n),
        "merchant_category": np.random.randint(0, 10, n),
        "distance_from_home": np.random.exponential(20, n),
        "is_foreign": np.random.binomial(1, 0.05, n),
        "num_transactions_today": np.random.poisson(3, n),
        "label": 0
    })

def make_fraud(n):
    return pd.DataFrame({
        "amount": np.random.lognormal(6, 1.5, n),
        "hour": np.random.choice([0,1,2,3,4,5,23], n),
        "day_of_week": np.random.randint(0, 7, n),
        "merchant_category": np.random.randint(0, 10, n),
        "distance_from_home": np.random.exponential(200, n),
        "is_foreign": np.random.binomial(1, 0.6, n),
        "num_transactions_today": np.random.poisson(10, n),
        "label": 1
    })

df = pd.concat([make_legit(n_legit), make_fraud(n_fraud)]).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/fraud_dataset.csv", index=False)
print(f"Dataset saved: {len(df)} rows, {df['label'].sum()} fraud cases")
