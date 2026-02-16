"""
Данные: NDVI временные ряды (GEE) + FAO Crop Calendar.
Для демо — синтетические NDVI и сроки созревания.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

try:
    import ee
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False


def fetch_ndvi_synthetic(n_samples: int = 80, seq_len: int = 52) -> tuple:
    """
    Синтетические NDVI временные ряды (еженедельные, 1 год).
    Имитирует типичную кривую: рост → пик → спад (созревание).
    """
    np.random.seed(45)
    X_ndvi = []
    y_days = []  # срок созревания в днях от посева

    for _ in range(n_samples):
        # Случайные параметры: дата посева, скорость роста, пик NDVI
        base_days = np.random.randint(80, 140)  # истинный срок созревания
        peak_ndvi = 0.5 + np.random.uniform(0.2, 0.4)
        phase = np.random.uniform(-2, 2)

        t = np.linspace(0, 1, seq_len)
        # Сигмоида: быстрый рост → плато → спад
        growth = 1 / (1 + np.exp(-12 * (t - 0.35)))
        decline = 1 - 1 / (1 + np.exp(-10 * (t - 0.7)))
        ndvi = 0.15 + peak_ndvi * growth * decline + np.sin(2 * np.pi * t + phase) * 0.03
        ndvi += np.random.randn(seq_len) * 0.02
        ndvi = np.clip(ndvi, 0.1, 0.95)

        # Добавляем шум к целевому сроку
        y_days.append(base_days + int(np.random.randn() * 8))

        X_ndvi.append(ndvi.astype(np.float32))

    return np.array(X_ndvi), np.array(y_days, dtype=np.float32)


def load_dataset(n_samples: int = 80, seq_len: int = 52) -> tuple:
    """
    Загружает датасет NDVI → срок созревания (дни).
    Возвращает (X, y), где X — [n_samples, seq_len], y — [n_samples].
    """
    return fetch_ndvi_synthetic(n_samples, seq_len)


def ndvi_to_dataframe(X: np.ndarray, y: np.ndarray, sample_idx: int = 0) -> pd.DataFrame:
    """Преобразует один сэмпл в DataFrame для визуализации."""
    weeks = np.arange(X.shape[1])
    return pd.DataFrame({"week": weeks, "NDVI": X[sample_idx], "maturity_days": y[sample_idx]})
