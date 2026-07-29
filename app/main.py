"""
API FastAPI que serve o modelo LSTM treinado (ver train_model.py).

Endpoints:
- POST /predict  -> recebe preços históricos, devolve a(s) previsão(ões)
- GET  /health    -> checagem simples de saúde da API
- GET  /metrics    -> monitoramento básico (latência, erros, uso de CPU/memória)
"""
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import psutil
import torch
import yfinance as yf
from fastapi import FastAPI, HTTPException, Query, Request

from app.model_def import TICKER, WINDOW_SIZE, LSTMModel
from app.schemas import (
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
    PricesResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("stock-api")

MODEL_DIR = Path(__file__).parent.parent / "model"

# guarda o modelo e o scaler carregados em memória (uma vez, no startup),
# em vez de recarregar do disco a cada requisição
ml_models: dict = {}


class Metrics:
    """Contador simples em memória usado para alimentar o endpoint /metrics."""

    def __init__(self):
        self.start_time = time.time()
        self.total_requests = 0
        self.total_errors = 0
        self.total_latency_ms = 0.0

    def record(self, latency_ms: float, is_error: bool):
        self.total_requests += 1
        self.total_latency_ms += latency_ms
        if is_error:
            self.total_errors += 1

    @property
    def avg_latency_ms(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.total_latency_ms / self.total_requests


metrics = Metrics()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Roda uma vez quando a API sobe (e uma vez quando ela desliga).
    Carregar o modelo aqui (em vez de dentro do endpoint) evita reconstruir a rede
    e reler os pesos do disco a cada requisição, o que deixaria a API muito lenta.
    """
    logger.info("Carregando modelo LSTM e scaler...")
    model = LSTMModel()
    model.load_state_dict(torch.load(MODEL_DIR / "lstm_model.pt", map_location="cpu"))
    model.eval()  # modo de inferência: desliga dropout (usado só durante o treino)
    ml_models["model"] = model
    ml_models["scaler"] = joblib.load(MODEL_DIR / "scaler.pkl")
    logger.info("Modelo carregado com sucesso.")
    yield  # a API fica rodando aqui; o que vem depois só roda no shutdown
    ml_models.clear()


app = FastAPI(
    title="Stock LSTM Prediction API",
    description="API para previsão do preço de fechamento da PETR4.SA usando um modelo LSTM.",
    lifespan=lifespan,
)

process = psutil.Process()  # referência ao processo atual, usada para medir CPU/memória em /metrics


@app.middleware("http")
async def monitoring_middleware(request: Request, call_next):
    """
    Intercepta TODA requisição que chega na API: mede quanto tempo ela demora,
    loga o resultado e atualiza os contadores globais usados em /metrics.
    É assim que cumprimos o requisito de "monitoramento com tempo de resposta".
    """
    start = time.perf_counter()
    is_error = False
    try:
        response = await call_next(request)  # processa a requisição normalmente
        is_error = response.status_code >= 400
        return response
    except Exception:
        is_error = True
        raise
    finally:
        latency_ms = (time.perf_counter() - start) * 1000
        metrics.record(latency_ms, is_error)
        logger.info(f"{request.method} {request.url.path} - {latency_ms:.2f}ms - error={is_error}")


@app.get("/health", response_model=HealthResponse)
def health():
    """Endpoint simples para saber se a API está no ar e o modelo foi carregado."""
    return HealthResponse(status="ok", model_loaded="model" in ml_models)


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    """Expõe os números coletados pelo middleware + uso de recursos do processo (CPU/memória)."""
    return MetricsResponse(
        total_requests=metrics.total_requests,
        total_errors=metrics.total_errors,
        avg_latency_ms=round(metrics.avg_latency_ms, 3),
        uptime_seconds=round(time.time() - metrics.start_time, 1),
        cpu_percent=process.cpu_percent(interval=0.1),
        memory_mb=round(process.memory_info().rss / (1024 * 1024), 2),
    )


@app.get("/prices", response_model=PricesResponse)
def get_prices(
    days: int = Query(
        default=WINDOW_SIZE, ge=WINDOW_SIZE, le=500,
        description="Quantos preços de fechamento retornar (mínimo o tamanho da janela do modelo).",
    ),
):
    """
    Endpoint utilitário: busca no Yahoo Finance os últimos preços de fechamento
    da PETR4.SA. Serve para gerar rapidamente uma lista de `prices` válida para
    testar o /predict, sem precisar baixar os dados manualmente.
    """
    df = yf.download(TICKER, period="2y", auto_adjust=True, progress=False)
    if df.empty or len(df) < days:
        raise HTTPException(status_code=503, detail="Não foi possível obter dados do Yahoo Finance.")
    prices = df["Close"].tail(days).values.flatten().tolist()
    return PricesResponse(ticker=TICKER, prices=prices)


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Recebe os últimos preços de fechamento e devolve a previsão para os próximos
    `days_ahead` dias. A previsão é recursiva: cada preço previsto é incorporado
    à janela para prever o dia seguinte (por isso o erro cresce quanto mais dias
    à frente se tenta prever).
    """
    model = ml_models.get("model")
    scaler = ml_models.get("scaler")
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")

    # usa só os últimos WINDOW_SIZE preços recebidos (o modelo foi treinado com janelas desse tamanho)
    window = list(request.prices[-WINDOW_SIZE:])
    if len(window) < WINDOW_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"É necessário informar pelo menos {WINDOW_SIZE} preços históricos.",
        )

    predictions = []
    with torch.no_grad():  # não estamos treinando, então não precisamos calcular gradientes
        for _ in range(request.days_ahead):
            # normaliza a janela atual com o MESMO scaler usado no treino (essencial:
            # normalizar com uma escala diferente geraria previsões sem sentido)
            scaled_window = scaler.transform(np.array(window).reshape(-1, 1))
            X = torch.tensor(scaled_window, dtype=torch.float32).reshape(1, WINDOW_SIZE, 1)
            pred_scaled = model(X).numpy()
            # desnormaliza para voltar a um preço em reais
            pred_price = float(scaler.inverse_transform(pred_scaled)[0, 0])
            predictions.append(pred_price)
            # desliza a janela: descarta o dia mais antigo e adiciona o preço previsto no fim,
            # para poder prever o dia seguinte a partir daqui
            window = window[1:] + [pred_price]

    return PredictResponse(ticker=TICKER, predictions=predictions)
