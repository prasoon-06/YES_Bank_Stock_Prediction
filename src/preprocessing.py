"""
src/preprocessing.py
Data loading, cleaning, and feature engineering for YES Bank stock closing price prediction.
"""
import pandas as pd
import numpy as np


def load_data(path: str) -> pd.DataFrame:
    """Load the raw YES Bank stock CSV."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Parse dates, sort chronologically, reset index."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%b-%y")
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create model-ready features from cleaned OHLC data.
    Target variable is 'Close'.
    """
    df = df.copy()

    # Calendar features
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month

    # YES Bank fraud case (Rana Kapoor) became public around Mar 2018
    df["Post_Fraud"] = (df["Date"] >= "2018-03-01").astype(int)

    # Price-action features from same-month OHLC (available at prediction time)
    df["HL_Spread"] = df["High"] - df["Low"]
    df["OC_Change"] = df["Close"] - df["Open"]
    df["OC_Change_Pct"] = (df["Close"] - df["Open"]) / df["Open"]
    df["HL_Pct"] = (df["High"] - df["Low"]) / df["Open"]

    # Lag features (previous months' closes — classic time series signal)
    df["Close_Lag1"] = df["Close"].shift(1)
    df["Close_Lag2"] = df["Close"].shift(2)
    df["Close_Lag3"] = df["Close"].shift(3)

    # Rolling statistics
    df["Close_RollMean3"] = df["Close"].shift(1).rolling(window=3).mean()
    df["Close_RollStd3"] = df["Close"].shift(1).rolling(window=3).std()

    # Drop rows with NaNs introduced by lag/rolling windows
    df = df.dropna().reset_index(drop=True)
    return df


def get_feature_target(df: pd.DataFrame, feature_cols=None):
    """Split engineered dataframe into X (features) and y (target = Close)."""
    if feature_cols is None:
        feature_cols = [
            "Open", "High", "Low",
            "HL_Spread", "OC_Change", "OC_Change_Pct", "HL_Pct",
            "Close_Lag1", "Close_Lag2", "Close_Lag3",
            "Close_RollMean3", "Close_RollStd3",
            "Month", "Post_Fraud",
        ]
    X = df[feature_cols]
    y = df["Close"]
    return X, y


def time_series_train_test_split(X, y, test_size: float = 0.2):
    """
    Chronological split — no shuffling, since this is time series data
    and shuffling would leak future information into training.
    """
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    return X_train, X_test, y_train, y_test