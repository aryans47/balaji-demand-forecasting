"""FastAPI service (requirement FR-09). Read-only apart from a stateless what-if endpoint.

Run locally:  make api   ->  http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid

from fastapi import FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from balaji_forecast.config import load_settings
from balaji_forecast.serving.artifacts import NotFound, ServingData, records

DISCLAIMER = "All data is synthetic and does not represent Balaji Wafers' actual business."

app = FastAPI(
    title="Balaji Wafers demand forecasting API",
    version="1.0.0",
    description="Weekly SKU x territory forecasts, distributor order recommendations and stock-out "
                f"alerts. {DISCLAIMER}",
)
log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(message)s")
_data: ServingData | None = None


def data() -> ServingData:
    global _data
    if _data is None:
        settings = load_settings()
        _data = ServingData.from_dir(settings.path("artifacts"), settings["replenishment"])
    return _data


def error(status: int, code: str, message: str, request: Request) -> JSONResponse:
    rid = getattr(request.state, "request_id", None)
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message, "request_id": rid}})


# -- middleware and error handlers ------------------------------------------------
@app.middleware("http")
async def request_log(request: Request, call_next):
    request.state.request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    ms = round(1000 * (time.perf_counter() - start), 1)
    response.headers["X-Request-ID"] = request.state.request_id
    log.info(json.dumps({"request_id": request.state.request_id, "method": request.method,
                         "path": request.url.path, "status": response.status_code, "ms": ms}))
    return response


@app.exception_handler(NotFound)
async def not_found(request: Request, exc: NotFound):
    return error(404, exc.code, exc.message, request)


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(x) for x in first.get("loc", []))
    return error(400, "invalid_parameter", f"{where}: {first.get('msg', 'invalid request')}", request)


@app.exception_handler(Exception)
async def server_error(request: Request, exc: Exception):
    log.exception("unhandled error")
    return error(500, "internal_error", "Unexpected error; see logs with this request_id", request)


# -- endpoints ----------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/v1/health", tags=["service"])
def health():
    """Liveness check with the current run and model information."""
    return {"status": "ok", **data().run_info(), "disclaimer": DISCLAIMER}


@app.get("/v1/meta", tags=["service"])
def meta():
    """SKUs, territories and distributors (for dropdowns)."""
    m = data().meta
    return {k: m.get(k) for k in ["products", "territories", "distributors", "history_through"]}


@app.get("/v1/history", tags=["forecasts"])
def history(sku_id: str, territory_id: str, weeks: int = Query(52, ge=1, le=78)):
    """Recorded sales and cleaned demand per week (most recent weeks)."""
    return {"sku_id": sku_id, "territory_id": territory_id,
            "weeks": records(data().history_rows(sku_id, territory_id, weeks))}


@app.get("/v1/forecast", tags=["forecasts"])
def forecast(sku_id: str, territory_id: str):
    """Forecast for weeks +1 to +4 with an 80% interval, top drivers and review flags."""
    return data().forecast_payload(sku_id, territory_id)


@app.get("/v1/replenishment", tags=["replenishment"])
def replenishment(distributor_id: str, sku_id: str | None = None):
    """Recommended orders with safety stock, reorder point and alert status."""
    return {"distributor_id": distributor_id,
            "recommendations": records(data().replenishment_rows(distributor_id, sku_id))}


@app.get("/v1/alerts", tags=["replenishment"])
def alerts(state: str | None = None,
           status: list[str] = Query(default=["Will stock out", "At risk", "Excess"]),
           limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
    """Stock-out risk and excess-stock list, most urgent first."""
    total, rows = data().alerts(state, status, limit, offset)
    return {"total": total, "limit": limit, "offset": offset, "alerts": records(rows)}


@app.get("/v1/accuracy", tags=["models"])
def accuracy(group_by: str = Query("overall", pattern="^(overall|horizon|category|state|festival)$"),
             model: str | None = None, split: str = Query("test", pattern="^(test|tune)$")):
    """Backtest WAPE, bias and MAE (percent)."""
    return {"group_by": group_by, "split": split, "rows": data().accuracy(group_by, model, split)}


class SimulateRequest(BaseModel):
    distributor_id: str = Field(examples=["D-GJ-AHM-01"])
    sku_id: str = Field(examples=["WAF-MS-045"])
    on_hand: float = Field(ge=0, examples=[500])
    in_transit: float = Field(0, ge=0, examples=[0])


@app.post("/v1/replenishment/simulate", tags=["replenishment"])
def simulate(req: SimulateRequest):
    """What-if: recommended order for a given stock position. Nothing is saved."""
    return data().simulate_order(req.distributor_id, req.sku_id, req.on_hand, req.in_transit)


@app.post("/v1/admin/reload", tags=["service"])
def reload(request: Request, x_api_key: str | None = Header(default=None)):
    """Reload artifacts after a deploy. Requires the X-API-Key header."""
    expected = os.environ.get("API_KEY")
    if not expected or x_api_key != expected:
        return error(401, "unauthorized", "Missing or wrong X-API-Key", request)
    global _data
    _data = None
    return {"status": "reloaded", **data().run_info()}
