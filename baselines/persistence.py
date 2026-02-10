import numpy as np


class PersistenceModel:
    """
    Naive persistence baseline for multi-step time series forecasting.

    Forecasts all future time steps as the last observed value
    in the input window.
    """

    def __init__(self, horizon=12):
        self.horizon = horizon

    def predict(self, X):
        """
        Parameters
        ----------
        X : np.ndarray
            Shape (N, input_len, n_features)
            Feature index 0 must be the target variable.

        Returns
        -------
        np.ndarray
            Shape (N, horizon)
        """
        last_value = X[:, -1, 0]
        return np.repeat(last_value[:, None], self.horizon, axis=1)


def evaluate_persistence(X, y_true, metric_fns):
    """
    Evaluate persistence baseline using given metric functions.

    Parameters
    ----------
    X : np.ndarray
        Input data (N, input_len, n_features)
    y_true : np.ndarray
        True future values (N, horizon)
    metric_fns : dict
        {"MAE": fn, "RMSE": fn, ...}

    Returns
    -------
    dict
        Metric results
    """
    model = PersistenceModel(horizon=y_true.shape[1])
    y_pred = model.predict(X)

    results = {}
    for name, fn in metric_fns.items():
        results[name] = fn(y_true, y_pred)

    return results
