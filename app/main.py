import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import psutil
import torch
from fastapi import FastAPI, HTTPException, Request

from app.model_def import TICKER, WINDOW_SIZE, LSTMModel
from app.schemas import HealthResponse, MetricsResponse, PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("stock-api")

MODEL_DIR = Path(__file__).parent.parent / "model"

ml_models: dict = {}


class Metrics:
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
    logger.info("Carregando modelo LSTM e scaler...")
    model = LSTMModel()
    model.load_state_dict(torch.load(MODEL_DIR / "lstm_model.pt", map_location="cpu"))
    model.eval()
    ml_models["model"] = model
    ml_models["scaler"] = joblib.load(MODEL_DIR / "scaler.pkl")
    logger.info("Modelo carregado com sucesso.")
    yield
    ml_models.clear()


app = FastAPI(
    title="Stock LSTM Prediction API",
    description="API para previsão do preço de fechamento da PETR4.SA usando um modelo LSTM.",
    lifespan=lifespan,
)

process = psutil.Process()


@app.middleware("http")
async def monitoring_middleware(request: Request, call_next):
    start = time.perf_counter()
    is_error = False
    try:
        response = await call_next(request)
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
    return HealthResponse(status="ok", model_loaded="model" in ml_models)


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    return MetricsResponse(
        total_requests=metrics.total_requests,
        total_errors=metrics.total_errors,
        avg_latency_ms=round(metrics.avg_latency_ms, 3),
        uptime_seconds=round(time.time() - metrics.start_time, 1),
        cpu_percent=process.cpu_percent(interval=0.1),
        memory_mb=round(process.memory_info().rss / (1024 * 1024), 2),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    model = ml_models.get("model")
    scaler = ml_models.get("scaler")
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")

    window = list(request.prices[-WINDOW_SIZE:])
    if len(window) < WINDOW_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"É necessário informar pelo menos {WINDOW_SIZE} preços históricos.",
        )

    predictions = []
    with torch.no_grad():
        for _ in range(request.days_ahead):
            scaled_window = scaler.transform(np.array(window).reshape(-1, 1))
            X = torch.tensor(scaled_window, dtype=torch.float32).reshape(1, WINDOW_SIZE, 1)
            pred_scaled = model(X).numpy()
            pred_price = float(scaler.inverse_transform(pred_scaled)[0, 0])
            predictions.append(pred_price)
            window = window[1:] + [pred_price]

    return PredictResponse(ticker=TICKER, predictions=predictions)
