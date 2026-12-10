"""Synthetic, dependency-light Phase 4D packaged sidecar."""
import hmac
import json
import os
import socket
import sys
import threading
import time
import urllib.request
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from starlette.responses import JSONResponse


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _local_http_opener():
    # The authenticated readiness check is fixed to loopback and must not
    # inherit proxy settings or follow a server-provided redirect.
    return build_opener(ProxyHandler({}), _NoRedirect())


def run() -> None:
    fault = sys.argv[1] if len(sys.argv) == 2 else ""
    if fault == "--fault-startup":
        time.sleep(30)
        return
    if fault == "--fault-malformed":
        print("not-json", flush=True)
        time.sleep(30)
        return
    try:
        startup = json.loads(sys.stdin.readline(512))
        secret = startup["secret"]
    except (ValueError, KeyError, TypeError) as exc:
        raise SystemExit("invalid private startup channel") from exc
    if not isinstance(secret, str) or len(secret) != 64 or any(c not in "0123456789abcdef" for c in secret):
        raise SystemExit("invalid session secret")

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    listener.setblocking(False)
    port = listener.getsockname()[1]
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.headers.get("host") != f"127.0.0.1:{port}":
            return JSONResponse({"detail": "invalid host"}, status_code=400)
        origin = request.headers.get("origin")
        if origin is not None and origin not in ("tauri://localhost", "http://tauri.localhost"):
            return JSONResponse({"detail": "invalid origin"}, status_code=403)
        return await call_next(request)

    def authenticate(authorization: str | None) -> None:
        if authorization is None or not hmac.compare_digest(authorization, f"Bearer {secret}"):
            raise HTTPException(401, "unauthorized")

    @app.get("/ready")
    async def ready(authorization: str | None = Header(default=None)):
        authenticate(authorization)
        return {"ready": True}

    @app.get("/synthetic")
    async def synthetic(authorization: str | None = Header(default=None)):
        authenticate(authorization)
        return {"message": "synthetic sidecar response", "data": {"sample": "offline-demo", "count": 3}}

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, workers=1,
                                           reload=False, access_log=False, log_level="error"))
    worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    worker.start()
    for _ in range(400):
        if server.started:
            break
        time.sleep(0.025)
    else:
        listener.close()
        raise SystemExit("server did not start")
    probe = urllib.request.Request(f"http://127.0.0.1:{port}/ready",
                                   headers={"Authorization": f"Bearer {secret}", "Host": f"127.0.0.1:{port}"})
    try:
        response_context = _local_http_opener().open(probe, timeout=2)
    except HTTPError as exc:
        raise SystemExit("readiness probe rejected") from exc
    with response_context as response:
        if response.status != 200:
            raise SystemExit("readiness probe failed")
    print(json.dumps({"protocol": 1, "port": port, "state": "ready"}), flush=True)
    if fault == "--fault-crash":
        time.sleep(0.8)
        os._exit(9)
    try:
        sys.stdin.readline()  # EOF is the parent's graceful shutdown request.
    finally:
        server.should_exit = True
        worker.join(timeout=4)
        if worker.is_alive():
            server.force_exit = True
            worker.join(timeout=1)
        listener.close()
        if worker.is_alive():
            os._exit(2)


if __name__ == "__main__":
    run()
