"""Bounded anonymous upload endpoint; forward only to isolated loopback OCR."""
import asyncio
from collections import deque
import time

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse

MAX_BYTES = 5 * 1024 * 1024
recent = deque()
slot = asyncio.Lock()


def error(status, message):
    return JSONResponse(status_code=status, content={'detail': message}, headers={'Cache-Control': 'no-store'})


def register_scan_route(app):
    @app.post('/v1/extract')
    async def extract_file(request: Request):
        now = time.monotonic()
        while recent and now - recent[0] >= 60:
            recent.popleft()
        if len(recent) >= 4 or slot.locked():
            return error(429, 'Scanner busy. Try again shortly.')
        recent.append(now)
        async with slot:
            mime = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
            if mime not in {'image/jpeg', 'image/png', 'image/webp', 'application/pdf', 'text/plain', 'message/rfc822', 'application/octet-stream'}:
                return error(415, 'Unsupported file format.')
            try:
                body = bytearray()
                async with asyncio.timeout(15):
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > MAX_BYTES:
                            return error(413, 'Maximum file size is 5 MiB.')
                        body.extend(chunk)
                if not body:
                    return error(422, 'Empty file.')
                async with httpx.AsyncClient(timeout=100, trust_env=False, follow_redirects=False) as client:
                    response = await client.post('http://127.0.0.1:8002/extract', content=bytes(body), headers={'Content-Type': mime})
                return JSONResponse(status_code=response.status_code, content=response.json(), headers={'Cache-Control': 'no-store'})
            except (httpx.HTTPError, TimeoutError, ValueError):
                return error(503, 'Scanner temporarily unavailable.')
