"""
Treina um modelo LSTM (PyTorch) para prever o preço de fechamento da PETR4.SA.

Uso:
    python train_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from app.model_def import TICKER, WINDOW_SIZE, LSTMModel

START_DATE = "2018-01-01"
TRAIN_SPLIT = 0.8
EPOCHS = 50
BATCH_SIZE = 32
PATIENCE = 5

MODEL_DIR = Path(__file__).parent / "model"
MODEL_DIR.mkdir(exist_ok=True)

device = torch.device("cpu")


def download_data() -> pd.DataFrame:
    print(f"Baixando histórico de {TICKER} desde {START_DATE}...")
    df = yf.download(TICKER, start=START_DATE, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"Nenhum dado retornado para {TICKER}")
    print(f"{len(df)} registros baixados.")
    return df


def build_windows(series: np.ndarray, window_size: int):
    X, y = [], []
    for i in range(window_size, len(series)):
        X.append(series[i - window_size:i, 0])
        y.append(series[i, 0])
    return np.array(X, dtype="float32"), np.array(y, dtype="float32")


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"mae": mae, "rmse": rmse, "mape": mape}


def main():
    df = download_data()
    close_prices = df[["Close"]].values.astype("float64")

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_prices)

    split_idx = int(len(scaled) * TRAIN_SPLIT)
    train_data = scaled[:split_idx]
    # inclui window_size de sobreposição para o teste ter contexto suficiente
    test_data = scaled[split_idx - WINDOW_SIZE:]

    X_train, y_train = build_windows(train_data, WINDOW_SIZE)
    X_test, y_test = build_windows(test_data, WINDOW_SIZE)

    X_train_t = torch.from_numpy(X_train).unsqueeze(-1)  # (N, window, 1)
    y_train_t = torch.from_numpy(y_train).unsqueeze(-1)
    X_test_t = torch.from_numpy(X_test).unsqueeze(-1)
    y_test_t = torch.from_numpy(y_test).unsqueeze(-1)

    # separa 10% do treino para validação (early stopping), mantendo ordem temporal
    val_size = max(1, int(len(X_train_t) * 0.1))
    X_fit, y_fit = X_train_t[:-val_size], y_train_t[:-val_size]
    X_val, y_val = X_train_t[-val_size:], y_train_t[-val_size:]

    print(f"Treino: {X_fit.shape[0]} amostras | Validação: {X_val.shape[0]} | Teste: {X_test_t.shape[0]}")

    train_loader = DataLoader(TensorDataset(X_fit, y_fit), batch_size=BATCH_SIZE, shuffle=True)

    model = LSTMModel().to(device)
    optimizer = torch.optim.Adam(model.parameters())
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = loss_fn(val_pred, y_val).item()

        print(f"Epoch {epoch}/{EPOCHS} - val_loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test_t).numpy()
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1))

    metrics = evaluate(y_true, y_pred)
    print(f"Métricas no conjunto de teste: {metrics}")

    torch.save(model.state_dict(), MODEL_DIR / "lstm_model.pt")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump({
            "ticker": TICKER,
            "window_size": WINDOW_SIZE,
            "train_samples": int(X_fit.shape[0]),
            "test_samples": int(X_test_t.shape[0]),
            **metrics,
        }, f, indent=2)

    print(f"Modelo, scaler e métricas salvos em {MODEL_DIR}/")


if __name__ == "__main__":
    main()
