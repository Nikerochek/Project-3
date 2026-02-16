"""
Визуализация NDVI динамики и результатов.
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_ndvi_dynamics(X: np.ndarray, n_samples: int = 5, title: str = "Динамика NDVI"):
    """График NDVI временных рядов для нескольких сэмплов."""
    fig, ax = plt.subplots(figsize=(10, 5))
    weeks = np.arange(X.shape[1])

    for i in range(min(n_samples, X.shape[0])):
        ax.plot(weeks, X[i], alpha=0.7, label=f"Участок {i+1}")

    ax.set_xlabel("Неделя")
    ax.set_ylabel("NDVI")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("ndvi_dynamics.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Сохранено: ndvi_dynamics.png")


def plot_prediction_vs_actual(y_true: np.ndarray, y_pred: np.ndarray):
    """Факт vs прогноз (срок созревания, дни)."""
    plt.figure(figsize=(6, 5))
    plt.scatter(y_true, y_pred, alpha=0.7, label="Участки: факт (ось X) vs прогноз (ось Y)")
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    plt.plot([mn, mx], [mn, mx], "k--", label="Идеальный прогноз (факт = прогноз)")
    plt.xlabel("Фактический срок созревания (дни)")
    plt.ylabel("Прогнозный срок созревания (дни)")
    plt.title("Срок созревания: факт vs прогноз")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("maturity_prediction.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Сохранено: maturity_prediction.png")
