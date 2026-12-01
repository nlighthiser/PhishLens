from ai.inference.review_policy import add_review
import os
import secrets
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    Request,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials,
)
from pydantic import BaseModel, Field

from ai.inference.url_runtime import CalibratedURLRuntime
from ai.inference.text_runtime import TextRuntime
from ai.inference.domain_validation import verify_domain


@asynccontextmanager
async def lifespan(app):
    token = os.environ.get("PHISHLENS_API_TOKEN", "")

    if len(token) < 32:
        raise RuntimeError("API authentication not configured.")

    app.state.token = token

    app.state.engines = {
        "website": CalibratedURLRuntime(),
        "email": TextRuntime("email"),
        "sms": TextRuntime("sms"),
    }

    yield

    app.state.engines.clear()


app = FastAPI(
    title="PhishLens API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

security = HTTPBearer(auto_error=False)


def authenticate(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )

    supplied = credentials.credentials.encode()
    expected = request.app.state.token.encode()

    if not secrets.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication.",
        )


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Invalid request format or input length."
        },
    )


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)

    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"

    return response


class AnalyzeRequest(BaseModel):
    kind: Literal["website", "email", "sms"]

    content: str = Field(
        min_length=1,
        max_length=20000,
    )


class DomainRequest(BaseModel):
    domain: str = Field(
        min_length=1,
        max_length=4096,
    )

    expected_domain: str | None = Field(
        default=None,
        max_length=253,
    )

    lookup_dns: bool = False


@app.get("/health")
def health(request: Request):
    return {
        "status": "online",
        "version": "1.0.0",
        "models": {
            name: "ready"
            for name in request.app.state.engines
        },
    }


@app.post(
    "/v1/analyze",
    dependencies=[Depends(authenticate)],
)
def analyze(payload: AnalyzeRequest, request: Request):
    engine = request.app.state.engines[payload.kind]

    try:
        result = engine.analyze(payload.content)

    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid analysis input.",
        )

    # PHISHLENS_SMS_V4
    if payload.kind == "sms":
        from ai.inference.sms_v4_runtime import analyze_sms_v4
        return analyze_sms_v4(payload.content)

    result["analysis_type"] = payload.kind

    return add_review(payload.kind, result)


@app.post(
    "/v1/domain",
    dependencies=[Depends(authenticate)],
)
def domain_check(payload: DomainRequest):
    try:
        return verify_domain(
            payload.domain,
            payload.expected_domain,
            payload.lookup_dns,
        )

    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid domain.",
        )
