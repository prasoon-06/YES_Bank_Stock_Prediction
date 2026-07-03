"""
src/utils.py
Evaluation, plotting, and model persistence helpers.
"""
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(y_true, y_pred, model_name="Model"):
    """Return a dict of MAE, RMSE, R2 and print a formatted summary."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"--- {model_name} Evaluation ---")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    return {"model": model_name, "MAE": mae, "RMSE": rmse, "R2": r2}


def plot_predictions(y_true, y_pred, model_name="Model"):
    """Plot actual vs predicted closing price."""
    plt.figure(figsize=(10, 5))
    plt.plot(y_true.values, label="Actual", marker="o")
    plt.plot(y_pred, label="Predicted", marker="x")
    plt.title(f"{model_name}: Actual vs Predicted Closing Price")
    plt.xlabel("Test Sample Index")
    plt.ylabel("Close Price")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_metric_comparison(results: list):
    """results = list of dicts from evaluate_model(). Bar chart comparing RMSE/R2 across models."""
    names = [r["model"] for r in results]
    rmse = [r["RMSE"] for r in results]
    r2 = [r["R2"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(names, rmse)
    axes[0].set_title("RMSE by Model (lower is better)")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(names, r2)
    axes[1].set_title("R2 Score by Model (higher is better)")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.show()


def save_model(model, path: str):
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {path}")


def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)