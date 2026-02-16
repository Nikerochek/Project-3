"""
LSTM для регрессии срока созревания (дни) по временным рядам NDVI.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class NDVI_LSTM(nn.Module):
    """LSTM: NDVI временной ряд → срок созревания (дни)."""

    def __init__(self, input_size: int = 1, hidden_size: int = 32, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def train_model(X: np.ndarray, y: np.ndarray, epochs: int = 100) -> tuple:
    """
    Обучает LSTM. X: [n, seq_len], y: [n] (дни).
    Возвращает (model, y_test, y_pred).
    """
    # Добавляем размерность для LSTM: [n, seq_len, 1]
    X_seq = X[:, :, np.newaxis]

    X_train, X_test, y_train, y_test = train_test_split(X_seq, y, test_size=0.2, random_state=42)

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)

    model = NDVI_LSTM(input_size=1, hidden_size=32, num_layers=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = criterion(pred, y_train_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t).numpy()

    return model, y_test, y_pred
