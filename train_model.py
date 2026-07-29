"""
Treina um modelo LSTM (PyTorch) para prever o preço de fechamento da PETR4.SA.

Uso:
    python train_model.py

Resumo da pipeline (útil para explicar o projeto):
1. Baixa o histórico de preços (yfinance)
2. Normaliza os preços entre 0 e 1 (redes neurais treinam melhor com dados nessa escala)
3. Transforma a série temporal em pares (janela de 60 dias -> preço do dia seguinte)
4. Treina uma LSTM, monitorando o erro em um conjunto de validação (early stopping)
5. Avalia no conjunto de teste (dados que o modelo nunca viu)
6. Salva o modelo treinado, o normalizador (scaler) e as métricas em disco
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

START_DATE = "2018-01-01"      # início do histórico usado para treinar
TRAIN_SPLIT = 0.8              # 80% dos dados (mais antigos) para treino, 20% (mais recentes) para teste
EPOCHS = 50                    # número máximo de passadas completas pelos dados de treino
BATCH_SIZE = 32                # quantas amostras o modelo vê por vez antes de ajustar os pesos
PATIENCE = 5                   # nº de épocas sem melhora no val_loss antes de parar o treino (early stopping)

MODEL_DIR = Path(__file__).parent / "model"
MODEL_DIR.mkdir(exist_ok=True)

device = torch.device("cpu")


def download_data() -> pd.DataFrame:
    """Baixa o histórico diário de preços do Yahoo Finance para o ticker configurado."""
    print(f"Baixando histórico de {TICKER} desde {START_DATE}...")
    df = yf.download(TICKER, start=START_DATE, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"Nenhum dado retornado para {TICKER}")
    print(f"{len(df)} registros baixados.")
    return df


def build_windows(series: np.ndarray, window_size: int):
    """
    Transforma uma série temporal em pares supervisionados (X, y):
    X = os `window_size` preços anteriores, y = o preço do dia seguinte.

    Exemplo com window_size=3 e série [10, 11, 12, 13, 14]:
        X=[10,11,12] -> y=13
        X=[11,12,13] -> y=14
    É assim que uma série temporal vira um problema de aprendizado supervisionado.
    """
    X, y = [], []
    for i in range(window_size, len(series)):
        X.append(series[i - window_size:i, 0])
        y.append(series[i, 0])
    return np.array(X, dtype="float32"), np.array(y, dtype="float32")


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calcula as métricas de erro pedidas no desafio, já em reais (preço real, não normalizado):
    - MAE (Mean Absolute Error): erro médio em R$, fácil de interpretar.
    - RMSE (Root Mean Square Error): parecido com o MAE, mas penaliza mais os erros grandes.
    - MAPE (Mean Absolute Percentage Error): erro médio em %, independe da escala do preço.
    """
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"mae": mae, "rmse": rmse, "mape": mape}


def main():
    # 1. Coleta: baixa o histórico e fica só com a coluna de fechamento (Close)
    df = download_data()
    close_prices = df[["Close"]].values.astype("float64")

    # 2. Pré-processamento: normaliza os preços para o intervalo [0, 1].
    # O MinMaxScaler é "ajustado" (fit) nos dados inteiros aqui por simplicidade;
    # o scaler é salvo junto com o modelo para desnormalizar as previsões depois.
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_prices)

    # Split temporal: treino = dados mais antigos, teste = dados mais recentes.
    # Diferente de um dataset "normal", não embaralhamos, pois isso vazaria informação
    # do futuro para o passado (não faz sentido treinar com dados "depois" do teste).
    split_idx = int(len(scaled) * TRAIN_SPLIT)
    train_data = scaled[:split_idx]
    # o teste inclui WINDOW_SIZE dias "emprestados" do treino, só para ter contexto
    # suficiente para prever o primeiro dia do período de teste
    test_data = scaled[split_idx - WINDOW_SIZE:]

    # 3. Monta as janelas deslizantes (ver docstring de build_windows)
    X_train, y_train = build_windows(train_data, WINDOW_SIZE)
    X_test, y_test = build_windows(test_data, WINDOW_SIZE)

    # PyTorch espera tensores no formato (nº de amostras, tamanho da janela, nº de features).
    # Aqui temos 1 feature só (o preço de fechamento), por isso o unsqueeze(-1).
    X_train_t = torch.from_numpy(X_train).unsqueeze(-1)  # (N, window, 1)
    y_train_t = torch.from_numpy(y_train).unsqueeze(-1)
    X_test_t = torch.from_numpy(X_test).unsqueeze(-1)
    y_test_t = torch.from_numpy(y_test).unsqueeze(-1)

    # separa mais 10% do treino para validação (usada só para decidir quando parar o
    # treino, o modelo nunca "aprende" diretamente com esses dados) - mantendo ordem temporal
    val_size = max(1, int(len(X_train_t) * 0.1))
    X_fit, y_fit = X_train_t[:-val_size], y_train_t[:-val_size]
    X_val, y_val = X_train_t[-val_size:], y_train_t[-val_size:]

    print(f"Treino: {X_fit.shape[0]} amostras | Validação: {X_val.shape[0]} | Teste: {X_test_t.shape[0]}")

    # DataLoader entrega os dados de treino em lotes (batches) embaralhados a cada época
    train_loader = DataLoader(TensorDataset(X_fit, y_fit), batch_size=BATCH_SIZE, shuffle=True)

    # 4. Treinamento
    model = LSTMModel().to(device)
    optimizer = torch.optim.Adam(model.parameters())  # ajusta os pesos do modelo a cada batch
    loss_fn = nn.MSELoss()  # erro quadrático médio: é o que o otimizador tenta minimizar

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        # --- fase de treino: o modelo ajusta os pesos com base no erro ---
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()          # zera os gradientes do batch anterior
            pred = model(xb)                # forward pass: o modelo faz uma previsão
            loss = loss_fn(pred, yb)         # calcula o erro entre previsto e real
            loss.backward()                   # backpropagation: calcula os gradientes
            optimizer.step()                   # atualiza os pesos do modelo

        # --- fase de validação: só mede o erro, não atualiza os pesos ---
        model.eval()
        with torch.no_grad():  # desliga o cálculo de gradiente (mais rápido, não precisamos dele aqui)
            val_pred = model(X_val)
            val_loss = loss_fn(val_pred, y_val).item()

        print(f"Epoch {epoch}/{EPOCHS} - val_loss: {val_loss:.6f}")

        # Early stopping: guarda os pesos sempre que o erro de validação melhora.
        # Se passar PATIENCE épocas seguidas sem melhora, para o treino e usa os
        # melhores pesos encontrados (evita que o modelo "decore" o treino/overfitting).
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)  # garante que ficamos com a melhor versão do modelo

    # 5. Avaliação final no conjunto de teste (dados nunca vistos pelo modelo)
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test_t).numpy()
    # desnormaliza (volta da escala 0-1 para preço em reais) antes de calcular as métricas
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1))

    metrics = evaluate(y_true, y_pred)
    print(f"Métricas no conjunto de teste: {metrics}")

    # 6. Exportação: salva tudo que a API precisa para fazer inferência depois
    torch.save(model.state_dict(), MODEL_DIR / "lstm_model.pt")   # pesos do modelo treinado
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")                    # normalizador (mesma escala do treino)
    with open(MODEL_DIR / "metrics.json", "w") as f:                   # métricas, só para referência/relatório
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
