# Phase 4D — desktop packaging feasibility report

**Initial trial:** 9 December 2026 (Asia/Kolkata)

**Final engineering closeout:** 10 December 2026 (Asia/Kolkata)

**Checkout:** `~/Projects/scholarlens-v2`, stable `v2` HEAD `df1af6a62c4cea1c9ec32367097f5ae53bb33bdd`

**Disposition:** **FEASIBILITY_SUCCESS for the bounded Linux prototype**. Production distribution and other operating systems remain unverified.

## Final engineering closeout

The disposition remains **FEASIBILITY_SUCCESS**. Final changes and verification are recorded separately from the original experiment under ignored `experiments/phase4d/artifacts/closeout-003/`; the original `artifacts/desktop-probe.json`, screenshots, and `artifacts/sidecar-measurements.json` remain untouched. The revised Linux bundle rebuilt successfully. It contains a 23,221,808-byte (22.15 MiB) sidecar and a 15,627,128-byte (14.90 MiB) desktop executable; the extracted `.deb` is 27,598,574 bytes (26.32 MiB). These are revised build sizes, not new performance measurements.

The targeted Vite 7.2.2 security update is present as exact Vite 7.3.8 in `package.json` and `package-lock.json`. Final `npm audit` reported **0 vulnerabilities** (0 info, low, moderate, high, critical); JSON output is saved in `artifacts/closeout-003/npm-audit.json`. `npm run build` and `npm run tauri build` both passed. No unrelated npm dependency was upgraded.

The final packaged-sidecar suite passed **4/4** tests in Bubblewrap's network-isolated namespace. The Rust process-group cleanup regression passed **1/1**: its direct group leader exited before the remaining child, and cleanup terminated the surviving group member. The final extracted GUI package passed **3/3 normal cycles and 4/4 failure cases** in the same network-isolated environment. The probe verified rendered `ready` status, the actual authenticated synthetic response, failure status for missing binary/malformed handshake/startup timeout, and a rendered failed/disconnected state after the child crash. Every normal desktop close returned exit code 0; all cases left no sidecar listener or live sidecar process group. New GUI result details, screenshots and machine-readable check totals are in `artifacts/closeout-003/desktop-probe.json`, neighboring files, and `verification-summary.json`. The final probe used the XWayland workaround `WEBKIT_DISABLE_DMABUF_RENDERER=1`.

Rust now keeps the direct child unreaped until its dedicated process group has no live members, including after an unexpected direct-child exit. Startup cleanup failures retain the child handle in failed state so shutdown can retry. Graceful shutdown cannot succeed merely because that direct child exited. Cleanup is bounded, applies TERM then KILL as needed, and requires two consecutive empty `/proc` scans before reaping; the group leader's unreaped PID prevents PGID reuse while signalling. Procfs enumeration can still race with a concurrent fork, so this is not a kernel-enforced containment boundary. An abrupt parent death before `PR_SET_PDEATHSIG` is installed is also a narrow remaining race. Rust and Python internal readiness clients disable proxy inheritance and automatic redirects; Python uses `ProxyHandler({})`, and Rust uses `no_proxy()` plus `Policy::none()`.

The three custom Tauri application commands are available to app windows/webviews by default. The experiment registers no shell or filesystem plugin. Production still requires explicit window-scoped command permissions and navigation restrictions, plus a broader local API and same-user threat review. This Linux-only prototype does not validate package compatibility across Linux distributions or Windows/macOS.

## Scope and setup

The preflight recheck found Rust/Cargo 1.100.1 with `x86_64-unknown-linux-gnu`, Node 24.21.0, npm 11.19.0, Python 3.11.16, PyInstaller 6.22.0 in the isolated experiment venv, WebKitGTK 4.1 (2.54.4), GTK 3, OpenSSL, a Hyprland Wayland/X11 graphical session, and 343 GB free disk. The frontend and Python experiment dependencies were already present in `experiments/phase4d/`; `uv.lock` and `src-tauri/Cargo.lock` were added. Cargo downloaded required crates from crates.io. The Tauri CLI stayed project-local. No system package, existing V1/V2 environment, model, PyTorch package, external inference service, production source, or Git metadata was changed.

The experimental React/TypeScript window communicates through three fixed Tauri commands. Rust launches the PyInstaller FastAPI/Uvicorn sidecar installed beside the desktop binary, sends a fresh random 256-bit session secret through private stdin, validates a bounded structured readiness line and authenticated `/ready` response, and retains the secret only on the Rust/Python side. The backend binds an OS-assigned `127.0.0.1` port with one worker and no reload. `/ready` and `/synthetic` require the token. Backend Host and Origin checks and the frontend CSP restrict local access; there is no generic proxy or shell permission. A same-user process can still inspect or interfere with another local process, so this is not a complete production security claim.

The built `.deb` was **extracted**, not system-installed, on this CachyOS/Arch host. It contained `usr/bin/phase4d-desktop` and `usr/bin/scholarlens-sidecar`. The app was launched from `/tmp` with `PATH=/usr/bin:/bin`; its native Wayland window displayed `ready` and an actual `offline-demo` response after the authenticated synthetic command. Screenshots are retained locally in ignored `experiments/phase4d/artifacts/desktop-ready.png` and `desktop-offline-response.png`; the latter shows the real response while external IP networking was isolated. The final build's XWayland graphical probes used `WEBKIT_DISABLE_DMABUF_RENDERER=1` because this graphics stack otherwise rendered a blank webview. The backend status display was corrected to show `starting` until Rust completed authentication.

## Acceptance gates

| Gate | Result | Direct evidence and limit |
| --- | --- | --- |
| D1 Standalone sidecar | **Pass** | The 23,220,296-byte one-file executable started three times from `/tmp` with restricted PATH, without invoking the development venv or an installed Python executable. It still depends on host glibc and other system libraries. |
| D2 Desktop integration | **Pass** | Actual Tauri window launched the sidecar from the extracted Linux bundle; `ps` showed the Rust desktop, PyInstaller bootloader, and Python child. |
| D3 Communication | **Pass** | Native Wayland and network-isolated XWayland windows displayed the genuine `{"sample":"offline-demo","count":3}` backend response, not a simulated frontend value. |
| D4 Network binding | **Pass** | `/proc/net/tcp` and `ss` showed only a dynamic `127.0.0.1` listener. Three direct starts used distinct ports; another occupied loopback port did not block startup. |
| D5 Authentication | **Pass** | Missing and wrong tokens received HTTP 401; the private token received HTTP 200. Invalid Host and Origin received 400 and 403. Rust confirmed authenticated readiness. |
| D6 Normal shutdown | **Pass** | Three bundled graphical cycles closed with exit code 0, with no remaining desktop, bootloader, Python child, or listener. Graceful EOF is followed by bounded group cleanup. |
| D7 Failure handling | **Pass** | Injected missing binary, malformed readiness, 12-second startup timeout, and post-ready child crash reached controlled `failed` status; no sidecar remained. Failure screenshots and measurements are ignored local artifacts. |
| D8 Offline execution | **Pass for this Linux setup** | Three graphical bundled cycles and all sidecar tests ran under Bubblewrap `--unshare-net`, with loopback and XWayland sockets preserved. A separate graphical run displayed the genuine synthetic response there. This namespace has no external IP route. Plain `unshare -n` and the default Codex sandbox were unsuitable because the former was denied and the latter denied socket creation. No ML or external API was used. |
| D9 Repeatability | **Pass** | Three consecutive bundled desktop startup/normal close cycles passed under the offline namespace. The direct packaged sidecar also passed three cycles. |

An additional abrupt-parent test sent `SIGKILL` to the desktop after startup. Three seconds later neither PyInstaller process nor the listener survived. This is one Linux observation; it does not prove cleanup for every crash, kernel failure, or platform. Linux `PR_SET_PDEATHSIG`, process groups, and stdin EOF support the observed behavior. A race before the parent-death signal is installed and same-user interference remain possible.

## Measurements

| Observation | Measured result | Method |
| --- | --- | --- |
| PyInstaller one-file sidecar | 23,220,296 bytes (22.15 MiB) | `stat` |
| Tauri desktop executable | 15,600,848 bytes (14.88 MiB) | extracted `.deb`, `stat` |
| Linux `.deb` | 27,581,468 bytes (26.30 MiB) | `stat`; compression makes it smaller than the sum of executables |
| Packaged sidecar startup | 0.395–0.428 s | three direct launches, process start to JSON readiness |
| Packaged sidecar shutdown | 0.264–0.265 s | stdin EOF to process exit, three launches |
| Desktop authenticated setup | 0.579–0.618 s | three graphical launches, process start to Rust's confirmed `ready` event |
| Desktop normal close | 0.365–0.372 s | window close request to process-tree absence, three launches |
| Sidecar peak sampled RAM | 60,708–60,832 KiB | 20 ms samples of bootloader + Python child RSS |
| Desktop peak sampled RAM | 454,508–456,660 KiB | sampled sum of desktop + bootloader + Python child RSS; shared pages can be counted more than once |

These are local warm-cache observations, not installer cold-start, sustained workload, unique-set-size, or memory-limit guarantees. The measured desktop memory includes the webview. Raw measurements are in ignored `experiments/phase4d/artifacts/sidecar-measurements.json` and `desktop-probe.json`.

## Distribution assessment and remaining work

**Linux.** Tauri documents WebKitGTK 4.1 and native development libraries as Linux prerequisites; the tested executable dynamically linked WebKitGTK 4.1, GTK 3 and libsoup 3. The extracted `.deb` running on CachyOS does not validate Debian installation or older distributions. PyInstaller documents that Linux output does not bundle glibc and can fail on hosts older than the build system; this build used glibc 2.44. Build and smoke-test against a deliberate minimum supported Linux baseline, then test actual installers on target distributions. Tauri requires a target-triple-suffixed sidecar input; the Linux bundle renamed it to the unsuffixed installed executable. [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/), [Tauri sidecars](https://v2.tauri.app/develop/sidecar/), [PyInstaller Linux compatibility](https://pyinstaller.org/en/stable/usage.html).

**CPU/CUDA and models.** Ship a small application shell with separately managed CPU and CUDA runtime variants rather than embedding the Phase 4C Qwen weights in this installer. Choose variants by verified hardware/runtime capability, and keep their embedding identities separate. Download model assets to application-owned writable storage only after an explicit user choice; pin the exact model revision, verify a published manifest/hash for each asset, reject partial or mismatched files, and keep resumable cache state. The previously tested Qwen revision and CPU/GPU settings are recorded in the Phase 4C report; no model asset or ML package was downloaded here. Treat this as a future implementation recommendation, not a verified full-stack packaging result. [Hugging Face file download reference](https://huggingface.co/docs/huggingface_hub/package_reference/file_download).

**Windows and macOS.** Build the Python sidecar and Tauri shell separately for each target OS and architecture. Tauri uses WebView2 on Windows and WKWebView on macOS; Windows native runtime/installer behavior and macOS Intel/Apple Silicon binaries, signing and notarization need their own build and runtime checks. PyInstaller output is OS-specific. No Windows or macOS executable was built or tested here. [Tauri process model](https://v2.tauri.app/concept/process-model/), [Tauri distribution](https://v2.tauri.app/distribute/), [PyInstaller operating mode](https://pyinstaller.org/en/stable/operating-mode.html).

**Licenses and releases.** Inventory and distribute the licenses/notices of the final bundled dependencies. PyMuPDF remains outside this spike; its documentation states AGPL or commercial licensing, so redistribution terms must be resolved before including it. Design signed installers and a trusted update channel; Tauri's updater requires signed artifacts. No signing, updater, comprehensive license audit, or production installer was implemented. The initial install showed a high-severity Vite advisory; the final targeted Vite 7.3.8 update and audit are recorded above. [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright), [Tauri updater](https://v2.tauri.app/plugin/updater/).

## Initial verification and disposition (historical baseline)

The original focused packaged-sidecar suite passed **3/3** tests inside the isolated network namespace. Its original graphical probe passed **3/3 normal cycles and 4/4 injected failure cases**; the separate abrupt-parent check had no surviving descendants after three seconds. Original `npm run build`, `npm run tauri build`, and `uv lock` completed. These historical results are preserved; the final closeout checks above use the revised build. Build outputs, screenshots, local logs, venv, and node modules remain ignored. No production files or Git metadata were modified.

The bounded Linux question is answered: Tauri can launch, authenticate, communicate with, supervise, and terminate this packaged Python/FastAPI sidecar without an end-user Python installation. Full ML distribution, cross-platform behavior, older Linux compatibility, production security, legal redistribution review, and release signing remain future gates. Phase 4 feasibility is complete after integration; Phase 5A canonical evidence architecture is next and has not started.
