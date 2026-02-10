import numpy as np
import torch
from utils.metrics import rmse, mae, mape


@torch.no_grad()
def evaluate_model(model, dataloader, device="cpu"):
    """
    Evaluate a trained deep learning model on a validation/test set.

    Returns:
        y_true: np.ndarray (N, horizon)
        y_pred: np.ndarray (N, horizon)
        metrics: dict
    """
    model.eval()
    model.to(device)

    y_true_all = []
    y_pred_all = []

    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)

        preds = model(X)

        y_true_all.append(y.cpu().numpy())
        y_pred_all.append(preds.cpu().numpy())

    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)

    metrics = {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred)
    }

    return y_true, y_pred, metrics


def persistence_baseline(y_history, horizon=12):
    """
    Persistence (naive) baseline:
    Forecasts all future steps as the last observed value.
    """
    last_value = y_history[:, -1]
    preds = np.repeat(last_value[:, None], horizon, axis=1)
    return preds


def evaluate_baseline(y_history, y_true):
    """
    Evaluate persistence baseline against ground truth.
    """
    preds = persistence_baseline(y_history, horizon=y_true.shape[1])

    metrics = {
        "MAE": mae(y_true, preds),
        "RMSE": rmse(y_true, preds),
        "MAPE": mape(y_true, preds)
    }

    return preds, metrics


def print_comparison(model_metrics, baseline_metrics):
    """
    Pretty-print model vs baseline comparison.
    """
    print("\n=== Model vs Baseline Performance ===")
    print(f"{'Metric':<10}{'Model':>12}{'Baseline':>12}")
    print("-" * 36)

    for k in model_metrics:
        print(f"{k:<10}{model_metrics[k]:>12.4f}{baseline_metrics[k]:>12.4f}")
