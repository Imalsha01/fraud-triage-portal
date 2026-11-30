import pandas as pd

FEATURE_COLUMNS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_diff",
    "dest_balance_diff",
    "amount_to_old_orig_ratio",
    "orig_zero_after_tx",
    "hour_of_day",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # Balance & amount behavioral features
    data["orig_balance_diff"] = data["oldbalanceOrg"] - data["newbalanceOrig"]
    data["dest_balance_diff"] = data["newbalanceDest"] - data["oldbalanceDest"]
    data["amount_to_old_orig_ratio"] = data["amount"] / (data["oldbalanceOrg"] + 1.0)
    data["orig_zero_after_tx"] = (
        (data["oldbalanceOrg"] > 0) & (data["newbalanceOrig"] == 0)
    ).astype(int)

    # Time feature (assuming each step is 1 hour)
    data["hour_of_day"] = data["step"] % 24

    # One-hot encode transaction types consistently
    type_dummies = pd.get_dummies(data["type"], prefix="type", dtype=int)
    data = pd.concat([data, type_dummies], axis=1)

    for col in FEATURE_COLUMNS:
        if col not in data.columns:
            data[col] = 0

    return data[FEATURE_COLUMNS]