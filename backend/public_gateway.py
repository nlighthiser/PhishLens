import os
import time
import asyncio
import json

from collections import deque
from contextlib import asynccontextmanager

import httpx

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


MAX_BODY = 96000
MAX_REQUESTS_PER_MINUTE = 120
MAX_ANALYSES_PER_MINUTE = 30

requests = deque()
analyses = deque()

lock = asyncio.Lock()
slots = asyncio.Semaphore(4)


@asynccontextmanager
async def lifespan(app):
    token = os.environ["PHISHLENS_API_TOKEN"]

    app.state.client = httpx.AsyncClient(
        base_url="http://127.0.0.1:8000",
        headers={
            "Authorization": f"Bearer {token}"
        },
        timeout=15.0,
        trust_env=False,
        follow_redirects=False,
    )

    yield

    await app.state.client.aclose()


app = FastAPI(
    title="PhishLens Public API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


def error(status, message):
    return JSONResponse(
        status_code=status,
        content={"detail": message},
        headers={"Cache-Control": "no-store"},
    )


async def allowed(bucket, limit):
    async with lock:
        now = time.monotonic()

        while bucket and now - bucket[0] >= 60:
            bucket.popleft()

        if len(bucket) >= limit:
            return False

        bucket.append(now)
        return True


@app.middleware("http")
async def limit_requests(request, call_next):
    if not await allowed(
        requests,
        MAX_REQUESTS_PER_MINUTE,
    ):
        return error(
            429,
            "Server busy. Try again shortly."
        )

    response = await call_next(request)

    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"

    return response


async def read_payload(request):
    content_type = request.headers.get(
        "content-type", ""
    ).split(";")[0].strip().lower()

    if content_type != "application/json":
        raise ValueError("Expected JSON.")

    body = bytearray()

    async with asyncio.timeout(10):
        async for chunk in request.stream():
            body.extend(chunk)

            if len(body) > MAX_BODY:
                raise ValueError("Request too large.")

    payload = json.loads(body)

    if not isinstance(payload, dict):
        raise ValueError("Invalid request.")

    return payload


async def forward(request, path, payload=None):
    try:
        async with asyncio.timeout(20):
            async with slots:
                if payload is None:
                    response = await (
                        request.app.state.client.get(path)
                    )
                else:
                    response = await (
                        request.app.state.client.post(
                            path,
                            json=payload,
                        )
                    )

        return JSONResponse(
            status_code=response.status_code,
            content=response.json(),
        )

    except (
        httpx.HTTPError,
        TimeoutError,
        ValueError,
    ):
        return error(
            503,
            "Analysis server unavailable."
        )


@app.get("/health")
async def health(request: Request):
    return await forward(request, "/health")


@app.post("/v1/analyze")
async def analyze(request: Request):
    if not await allowed(
        analyses,
        MAX_ANALYSES_PER_MINUTE,
    ):
        return error(
            429,
            "Analysis limit reached. Try again shortly."
        )

    try:
        payload = await read_payload(request)

        kind = payload.get("kind")
        content = payload.get("content")

        limits = {
            "website": 4096,
            "email": 20000,
            "sms": 5000,
        }

        if not isinstance(kind, str):
            raise ValueError()

        if kind not in limits:
            raise ValueError()

        if not isinstance(content, str):
            raise ValueError()

        if not content.strip():
            raise ValueError()

        if len(content) > limits[kind]:
            raise ValueError()

    except (ValueError, TimeoutError):
        return error(422, "Invalid analysis input.")

    return await forward(
        request,
        "/v1/analyze",
        {
            "kind": kind,
            "content": content,
        },
    )


@app.post("/v1/domain")
async def domain(request: Request):
    if not await allowed(
        analyses,
        MAX_ANALYSES_PER_MINUTE,
    ):
        return error(429, "Server busy.")

    try:
        payload = await read_payload(request)

        domain = payload.get("domain")
        expected = payload.get("expected_domain")

        if not isinstance(domain, str):
            raise ValueError()

        if not domain.strip() or len(domain) > 4096:
            raise ValueError()

        if expected is not None:
            if not isinstance(expected, str):
                raise ValueError()

            if len(expected) > 253:
                raise ValueError()

    except (ValueError, TimeoutError):
        return error(422, "Invalid domain input.")

    return await forward(
        request,
        "/v1/domain",
        {
            "domain": domain,
            "expected_domain": expected,
            "lookup_dns": False,
        },
    )

from backend.scan_gateway import register_scan_route
register_scan_route(app)

from backend.sender_verify import register_sender_route
register_sender_route(app)
