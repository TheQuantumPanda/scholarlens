# Phase 4D Linux desktop packaging spike

This isolated experiment packages a synthetic FastAPI/Uvicorn process with PyInstaller and starts it from a Tauri 2 desktop window. It does not import the ScholarLens research backend or any ML package. The frontend invokes only `backend_status`, `get_synthetic_data`, and `stop_backend`; Rust owns startup, the random session secret, fixed loopback requests, and process cleanup. The supervisor is Linux x86-64 specific (`setsid`, `/proc`, and `PR_SET_PDEATHSIG`).

## Rebuild on the tested host

The tested host had Rust/Cargo 1.100.1, target `x86_64-unknown-linux-gnu`, Node 24.21.0, npm 11.19.0, Python 3.11.16, WebKitGTK 4.1, GTK 3, OpenSSL, a Hyprland Wayland/X11 graphical session, and adequate disk. The project-local Tauri CLI is in `node_modules`; no global CLI is needed. `uv.lock`, `package-lock.json`, and `src-tauri/Cargo.lock` pin the experiment dependencies. Python and frontend packages stay in `.venv` and `node_modules`; Cargo uses its normal cache. Rebuild only this experiment:

```bash
cd ~/Projects/scholarlens-v2/experiments/phase4d
uv sync --locked --python 3.11
npm ci
npm audit
.venv/bin/pyinstaller --noconfirm --clean --onefile \
  --name scholarlens-sidecar-x86_64-unknown-linux-gnu \
  --distpath artifacts/dist --workpath artifacts/build --specpath artifacts backend/app.py
mkdir -p src-tauri/binaries
cp artifacts/dist/scholarlens-sidecar-x86_64-unknown-linux-gnu src-tauri/binaries/
npm run build
npm run tauri build
```

Tauri requires the target-triple suffix on the input under `src-tauri/binaries/`. The Linux bundle installs the sidecar as `scholarlens-sidecar` next to the desktop executable. The tested `.deb` was built on CachyOS/Arch and extracted, not installed or tested on Debian. It dynamically depends on host glibc and native libraries.

## Focused verification

The host allowed Bubblewrap `--unshare-net` while retaining loopback and the graphical Unix sockets; plain `unshare -n` was denied. The graphical probe requires an active XWayland-compatible session, `xdotool`, `grim`, `xprop`, and Tesseract's installed `afr` language data for OCR. On this graphics stack, launches set `WEBKIT_DISABLE_DMABUF_RENDERER=1` to avoid blank XWayland rendering. Tests run from a restricted PATH and `/tmp` or the project directory, not the development venv. Generated outputs are ignored under `artifacts/`.

```bash
cd ~/Projects/scholarlens-v2/experiments/phase4d
cargo test --offline --manifest-path src-tauri/Cargo.toml
bwrap --unshare-net --dev-bind / / --proc /proc --chdir "$PWD" \
  --setenv PYTHONDONTWRITEBYTECODE 1 \
  .venv/bin/pytest -q -p no:cacheprovider tests/test_packaged_sidecar.py
bwrap --unshare-net --dev-bind / / --proc /proc --chdir "$PWD" \
  --setenv PYTHONDONTWRITEBYTECODE 1 \
  .venv/bin/python tests/probe_desktop.py
```

The direct packaged-sidecar tests cover three bounded start/stop cycles, missing/wrong/valid authentication, Host/Origin rejection, loopback binding, occupied-port coexistence, malformed and timed-out startup, cleanup, and readiness behavior under hostile proxy variables with redirects refused. The Rust regression exits the process-group leader before cleanup and verifies that a surviving descendant is terminated. The GUI probe checks three normal cycles, actual rendered ready/failed/disconnected text, the genuine authenticated response, normal exit code zero, missing executable, malformed handshake, startup timeout, child crash, process-tree cleanup, and listener cleanup. It writes the final probe results to `artifacts/closeout-003/`; no broad performance measurements are repeated.

## Process and communication boundaries

The backend binds an OS-assigned port on `127.0.0.1`, uses one Uvicorn worker without reload, and checks `Host` and permitted `Origin` values. Rust creates a fresh 256-bit secret for each launch, sends it only on private stdin, validates a bounded JSON readiness handshake, and confirms authenticated readiness before exposing `ready`. Rust's fixed loopback HTTP client disables proxies and redirects. Python's internal readiness opener also disables proxy inheritance and redirects. Both backend endpoints require authentication; the frontend never receives the token. Startup is bounded to twelve seconds and individual HTTP requests to two seconds.

The Rust supervisor keeps the direct child unreaped while it signals and inspects the dedicated process group, which prevents PGID reuse during cleanup. Shutdown first sends stdin EOF, then applies bounded TERM/KILL handling and waits for two consecutive empty `/proc` scans. Procfs enumeration can still race with a concurrent fork, and this is not kernel-enforced cgroup containment. `PR_SET_PDEATHSIG` has an unavoidable setup window before it is installed. Same-user processes can inspect or interfere with local processes.

The prototype registers no shell or filesystem plugin. It exposes three custom application commands, which Tauri makes available to application windows/webviews by default. Production still needs explicit window-scoped command permissions and navigation restrictions. Do not add arbitrary shell or generic HTTP proxy commands.

## Distribution limits

This is one Linux-host feasibility result, not distribution compatibility or cross-platform validation. Linux packaging must select a minimum glibc baseline and test actual target distributions. Windows/WebView2 and macOS/WKWebView builds and runtime requirements remain unverified. The proposed ML distribution uses separately managed CPU and CUDA Python runtime variants plus separately managed, pinned model assets in application-owned storage; no ML runtime or model assets were bundled here. Full ML packaging, model integrity/download lifecycle, dependency licensing (including unresolved PyMuPDF redistribution terms), installer signing, trusted updates, and production security remain open. See [the Phase 4D experimental report](../../docs/phase4d-experimental-report.md).
