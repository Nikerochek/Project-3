"""
Метрика: MAE в днях.
"""

import numpy as np


def mae_days(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error в днях."""
    return float(np.mean(np.abs(y_true - y_pred)))
