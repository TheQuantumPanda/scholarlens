"""Sample cold one-file startup, shutdown, and aggregate process-tree RSS."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "artifacts/dist/scholarlens-sidecar-x86_64-unknown-linux-gnu"


def rss_tree(pid):
    ids = [pid]
    for current in ids:
        try:
            children = Path(f"/proc/{current}/task/{current}/children").read_text()
            ids.extend(int(x) for x in children.split())
        except FileNotFoundError:
            pass
    total = 0
    for current in ids:
        try:
            status = Path(f"/proc/{current}/status").read_text()
            total += int(next(line.split()[1] for line in status.splitlines() if line.startswith("VmRSS:")))
        except (FileNotFoundError, StopIteration):
            pass
    return total


def measure():
    secret = secrets.token_hex(32)
    started = time.monotonic()
    p = subprocess.Popen([str(BINARY)], cwd="/tmp", env={"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"]},
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    samples = []
    running = True

    def sample():
        while running:
            samples.append(rss_tree(p.pid))
            time.sleep(0.02)

    thread = threading.Thread(target=sample)
    thread.start()
    try:
        p.stdin.write(json.dumps({"secret": secret}) + "\n")
        p.stdin.flush()
        ready = json.loads(p.stdout.readline())
        ready_s = time.monotonic() - started
        assert ready["state"] == "ready"
        closing = time.monotonic()
        p.stdin.close()
        p.wait(timeout=8)
        close_s = time.monotonic() - closing
        assert p.returncode == 0
        return {"ready_s": round(ready_s, 3), "close_s": round(close_s, 3),
                "peak_sampled_process_tree_rss_kib": max(samples, default=0)}
    finally:
        running = False
        thread.join()
        if p.poll() is None:
            p.kill()
            p.wait()


if __name__ == "__main__":
    result = [measure() for _ in range(3)]
    (ROOT / "artifacts/sidecar-measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
