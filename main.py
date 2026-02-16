"""
Прогноз срока созревания посевов по временным рядам NDVI.
Студенческий проект: LSTM, MAE в днях.
"""

from data_loader import load_dataset
from model import train_model
from evaluate import mae_days
from visualize import plot_ndvi_dynamics, plot_prediction_vs_actual


def main():
    print("Загрузка данных (NDVI временные ряды)...")
    X, y = load_dataset(n_samples=80, seq_len=52)
    print(f"Сэмплов: {X.shape[0]}, длина ряда: {X.shape[1]} недель")

    print("\nОбучение LSTM...")
    model, y_test, y_pred = train_model(X, y, epochs=150)

    mae = mae_days(y_test, y_pred)
    print(f"\nMAE: {mae:.1f} дней")

    print("\nВизуализация...")
    plot_ndvi_dynamics(X, n_samples=5)
    plot_prediction_vs_actual(y_test, y_pred)

    print("\nГотово. Результаты: ndvi_dynamics.png, maturity_prediction.png")


if __name__ == "__main__":
    main()
