"""Checks the actual PyInstaller executable, independent of the development venv."""
import json
import os
from pathlib import Path
import secrets
import select
import signal
import subprocess
import importlib.util
import sys
import time
import urllib.error
import urllib.request

BINARY = Path(__file__).resolve().parents[1] / "artifacts/dist/scholarlens-sidecar-x86_64-unknown-linux-gnu"


def query(port, route, secret=None, host=None, origin=None):
    headers = {"Host": host or f"127.0.0.1:{port}"}
    if secret is not None:
        headers["Authorization"] = f"Bearer {secret}"
    if origin is not None:
        headers["Origin"] = origin
    request = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, None


def group_has_live_members(pgid):
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            rest = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if int(rest[2]) == pgid and rest[0] not in ("Z", "X"):
                return True
        except (FileNotFoundError, PermissionError, ValueError, IndexError):
            continue
    return False


def wait_group_empty(pgid, timeout):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if not group_has_live_members(pgid):
            return True
        time.sleep(0.04)
    return not group_has_live_members(pgid)


def cleanup(child):
    pgid = child.pid  # start_new_session keeps this group ID reserved until wait().
    if child.stdin and not child.stdin.closed:
        child.stdin.close()
    if not wait_group_empty(pgid, 1):
        os.killpg(pgid, signal.SIGTERM)
        if not wait_group_empty(pgid, 2):
            os.killpg(pgid, signal.SIGKILL)
            assert wait_group_empty(pgid, 3), "sidecar process group survived SIGKILL"
    child.wait(timeout=2)


def start_sidecar(secret=None, env=None, *args):
    secret = secret or secrets.token_hex(32)
    merged_env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"]}
    if env:
        merged_env.update(env)
    child = subprocess.Popen(
        [str(BINARY), *args], cwd="/tmp", env=merged_env, start_new_session=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    child.stdin.write(json.dumps({"secret": secret}) + "\n")
    child.stdin.flush()
    return child, secret


def read_ready(child, timeout=12):
    ready_at = time.monotonic() + timeout
    assert select.select([child.stdout], [], [], max(0, ready_at - time.monotonic()))[0], "sidecar readiness timed out"
    line = child.stdout.readline()
    assert line, "sidecar exited before readiness"
    return json.loads(line)


def test_three_packaged_cycles():
    assert BINARY.is_file()
    ports = []
    for _ in range(3):
        child, secret = start_sidecar()
        try:
            started = time.monotonic()
            ready = read_ready(child)
            assert ready == {"protocol": 1, "port": ready["port"], "state": "ready"}
            port = ready["port"]
            ports.append(port)
            assert time.monotonic() - started < 12
            assert query(port, "ready")[0] == 401
            assert query(port, "ready", "wrong")[0] == 401
            assert query(port, "ready", secret) == (200, {"ready": True})
            assert query(port, "synthetic", secret)[1]["data"]["sample"] == "offline-demo"
            assert query(port, "ready", secret, host="evil.test")[0] == 400
            assert query(port, "ready", secret, origin="https://evil.test")[0] == 403
            assert any(line.split()[1].endswith(f":{port:04X}") and line.split()[1].startswith("0100007F:")
                       for line in Path("/proc/net/tcp").read_text().splitlines()[1:])
        finally:
            cleanup(child)
        assert child.returncode == 0, child.stderr.read()
        try:
            query(port, "ready", secret)
            assert False, "listener survived shutdown"
        except urllib.error.URLError:
            pass
    assert all(port > 0 for port in ports)


def test_fault_handshakes_are_bounded_and_cleaned():
    for flag, expected in (("--fault-malformed", "not-json"), ("--fault-startup", None)):
        child = subprocess.Popen([str(BINARY), flag], cwd="/tmp", start_new_session=True,
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True)
        try:
            if expected:
                assert select.select([child.stdout], [], [], 12)[0], "malformed handshake timed out"
                assert child.stdout.readline().strip() == expected
            else:
                assert select.select([child.stdout], [], [], 0.3)[0] == [], "startup fault unexpectedly became ready"
        finally:
            cleanup(child)


def test_occupied_port_does_not_block_dynamic_binding():
    import socket
    occupied = socket.socket()
    occupied.bind(("127.0.0.1", 0))
    occupied.listen()
    child, secret = start_sidecar()
    try:
        ready = read_ready(child)
        assert ready["port"] != occupied.getsockname()[1]
        assert query(ready["port"], "ready", secret)[0] == 200
    finally:
        cleanup(child)
        occupied.close()
    assert child.returncode == 0


def test_readiness_ignores_proxy_environment_and_rejects_redirects(monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    app_path = Path(__file__).resolve().parents[1] / "backend/app.py"
    spec = importlib.util.spec_from_file_location("phase4d_backend_app", app_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _local_http_opener = module._local_http_opener

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            if self.path == "/start":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/target")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    import threading
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/start")
        try:
            _local_http_opener().open(request, timeout=2)
            assert False, "redirect was followed"
        except urllib.error.HTTPError as error:
            assert error.code == 302
        assert seen == ["/start"], "redirect target was contacted"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
