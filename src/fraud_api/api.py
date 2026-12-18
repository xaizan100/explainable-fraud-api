"""HTTP layer. Run locally with:  uvicorn fraud_api.api:app --reload"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import STATIC_DIR
from .schemas import BatchRequest, BatchResponse, Prediction, Transaction
from .service import FraudService


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at start-up, not on every request.
    if not hasattr(app.state, "service"):
        app.state.service = FraudService()
    yield


app = FastAPI(
    title="Explainable Fraud Detection API",
    version=__version__,
    description=(
        "Scores card transactions for fraud and explains every decision with SHAP. "
        "Built from a final-year research project on explainable ML."
    ),
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _service(request: Request) -> FraudService:
    return request.app.state.service


@app.get("/", include_in_schema=False)
def demo_page():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["service"])
def health(request: Request):
    return {"status": "ok", "model_version": _service(request).model_version}


@app.get("/model", tags=["service"])
def model_info(request: Request):
    """Model version, training details and test-set results."""
    return _service(request).metadata


@app.get("/examples", tags=["service"])
def examples(request: Request):
    """Real transactions from the held-out test set, for trying the API."""
    return _service(request).examples


@app.post("/predict", response_model=Prediction, tags=["scoring"])
def predict(
    transaction: Transaction,  # type: ignore[valid-type]
    request: Request,
    explain: bool = Query(True, description="Include SHAP reasons (slower)"),
):
    return _service(request).predict([transaction.model_dump()], explain=explain)[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["scoring"])
def predict_batch(
    body: BatchRequest,
    request: Request,
    explain: bool = Query(False, description="Include SHAP reasons (slower)"),
):
    rows = [t.model_dump() for t in body.transactions]
    return {"predictions": _service(request).predict(rows, explain=explain)}


@app.get("/monitoring", tags=["service"])
def monitoring(request: Request):
    """Request counts, latency and input drift (PSI) for recent traffic."""
    monitor = _service(request).monitor
    return {"stats": monitor.stats(), "drift": monitor.drift()}
