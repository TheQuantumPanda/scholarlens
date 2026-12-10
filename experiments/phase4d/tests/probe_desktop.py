"""Real XWayland lifecycle probe; writes closeout evidence under ignored artifacts."""
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts/closeout-003"
EXE = OUT_DIR / "extracted/usr/bin/phase4d-desktop"
OUT = OUT_DIR / "desktop-probe.json"


def process_rows():
    output = subprocess.check_output(["ps", "-eo", "pid=,ppid=,pgid=,rss=,comm="], text=True)
    return [line.split(maxsplit=4) for line in output.splitlines()]


def descendants(parent):
    rows = process_rows()
    selected = {str(parent)}
    while True:
        prior = len(selected)
        selected.update(row[0] for row in rows if row[1] in selected)
        if len(selected) == prior:
            break
    return [row for row in rows if row[0] in selected]


def window_for(pid):
    result = subprocess.run(["xdotool", "search", "--pid", str(pid), "--name", "Phase 4D Sidecar"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    if result.returncode != 0 or not result.stdout.strip():
        return None
    window = result.stdout.splitlines()[-1]
    props = subprocess.run(["xprop", "-id", window, "_NET_WM_NAME", "_NET_WM_PID"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return window if "Phase 4D Sidecar" in props.stdout and f"= {pid}" in props.stdout else None


def screenshot_text(window, name):
    geo = subprocess.check_output(["xdotool", "getwindowgeometry", "--shell", window], text=True, stderr=subprocess.DEVNULL)
    values = dict(line.split("=", 1) for line in geo.splitlines() if "=" in line)
    image = OUT_DIR / f"{name}.png"
    text_file = OUT_DIR / f"{name}.txt"
    region = f'{values["X"]},{values["Y"]} {values["WIDTH"]}x{values["HEIGHT"]}'
    subprocess.run(["grim", "-g", region, str(image)], check=True)
    result = subprocess.run(["tesseract", "-l", "afr", str(image), "stdout"], capture_output=True, text=True, check=True)
    text_file.write_text(result.stdout)
    return result.stdout.lower()


def wait_for_ui(window, name, predicate, timeout=6):
    until = time.monotonic() + timeout
    observed = ""
    while time.monotonic() < until:
        observed = screenshot_text(window, name)
        if predicate(observed):
            return observed
        time.sleep(0.25)
    return observed


def probe(fault=""):
    env = dict(os.environ, PATH="/usr/bin:/bin", GDK_BACKEND="x11", WEBKIT_DISABLE_DMABUF_RENDERER="1")
    if fault:
        env["PHASE4D_FAULT"] = fault
    else:
        env.pop("PHASE4D_FAULT", None)
    started = time.monotonic()
    app = subprocess.Popen([str(EXE)], cwd="/tmp", env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    events = []

    def read_events():
        for line in app.stderr:
            if line.startswith("phase4d setup status:"):
                events.append((time.monotonic() - started, line.strip()))

    reader = threading.Thread(target=read_events, daemon=True)
    reader.start()
    try:
        window = None
        deadline = time.monotonic() + 20
        peak_kib = 0
        sidecar_seen = False
        while time.monotonic() < deadline:
            window = window_for(app.pid)
            rows = descendants(app.pid)
            peak_kib = max(peak_kib, sum(int(row[3]) for row in rows))
            sidecar_seen |= any("scholarlens-sid" in row[4] for row in rows)
            if window and events and (sidecar_seen or fault in ("missing", "malformed", "startup")):
                if fault != "startup" or time.monotonic() - started > 13:
                    break
            time.sleep(0.1)
        assert window, f"no desktop window for {fault or 'normal'}"
        assert events, "missing Rust setup outcome"
        setup_state = events[0][1].rsplit(" ", 1)[-1]
        expected_setup = "ready" if not fault or fault == "crash" else "failed"
        assert setup_state == expected_setup, (fault, events)
        if not fault:
            ui = wait_for_ui(window, "normal-ready", lambda text: re.search(r"backend\s*:\s*ready", text))
            assert re.search(r"backend\s*:\s*ready", ui), f"UI did not show ready: {ui}"
            geo = subprocess.check_output(["xdotool", "getwindowgeometry", "--shell", window], text=True, stderr=subprocess.DEVNULL)
            values = dict(line.split("=", 1) for line in geo.splitlines() if "=" in line)
            # The first fixed action button is within the prototype's bounded window layout.
            subprocess.run(["xdotool", "mousemove", str(int(values["X"]) + 220),
                            str(int(values["Y"]) + 245), "click", "1"], check=True, capture_output=True)
            response_ui = wait_for_ui(window, "normal-response",
                                      lambda text: "synthetic sidecar response" in text and "offline-demo" in text,
                                      timeout=5)
            assert "synthetic sidecar response" in response_ui and "offline-demo" in response_ui, response_ui
        elif fault == "crash":
            ui = wait_for_ui(window, "crash-state",
                             lambda text: re.search(r"backend\s*:\s*(failed|disconnected)", text), timeout=8)
            assert re.search(r"backend\s*:\s*(failed|disconnected)", ui), f"UI did not report child crash: {ui}"
        else:
            ui = wait_for_ui(window, f"failure-{fault}",
                             lambda text: re.search(r"backend\s*:\s*failed", text), timeout=6)
            assert re.search(r"backend\s*:\s*failed", ui), f"UI did not show failed: {ui}"

        if not fault:
            assert any("scholarlens-sid" in row[4] for row in descendants(app.pid)), "sidecar absent"
        if fault:
            until = time.monotonic() + 5
            while time.monotonic() < until and any("scholarlens-sid" in row[4] for row in descendants(app.pid)):
                time.sleep(0.1)
            assert not any("scholarlens-sid" in row[4] for row in descendants(app.pid)), "failed sidecar survived"

        rows_before = descendants(app.pid)
        peak_kib = max(peak_kib, sum(int(row[3]) for row in rows_before))
        groups = {row[2] for row in rows_before if "scholarlens-sid" in row[4]}
        closed = time.monotonic()
        subprocess.run(["xdotool", "windowclose", window], check=True, capture_output=True)
        app.wait(timeout=10)
        reader.join(timeout=2)
        if not fault:
            assert app.returncode == 0, f"normal desktop exit code {app.returncode}"
        time.sleep(0.3)
        assert not descendants(app.pid), "process tree survived window close"
        assert not any(row[2] in groups and "scholarlens-sid" in row[4] for row in process_rows()), "orphaned bootloader process group"
        listeners = subprocess.check_output(["ss", "-ltnp"], text=True)
        assert "scholarlens-sid" not in listeners, "orphaned sidecar listener"
        return {"fault": fault or "normal", "setup_status_s": round(events[0][0], 3),
                "setup_status": events[0][1], "ui_state_verified": True,
                "authenticated_response_verified": not bool(fault),
                "launch_to_close_s": round(closed-started, 3),
                "close_s": round(time.monotonic()-closed, 3), "peak_sampled_rss_kib": peak_kib,
                "sidecar_seen": sidecar_seen, "exit_code": app.returncode}
    finally:
        if app.poll() is None:
            app.kill()
            app.wait(timeout=5)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = [probe() for _ in range(3)]
    result += [probe(fault) for fault in ("missing", "malformed", "startup", "crash")]
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
