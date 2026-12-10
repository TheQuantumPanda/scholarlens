#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use getrandom::fill;
use reqwest::{blocking::Client, redirect::Policy};
use serde::Deserialize;
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    os::unix::process::CommandExt,
    process::{Child, ChildStdin, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};
use tauri::{Manager, State};

const SIDECAR: &str = "scholarlens-sidecar";
struct Backend {
    child: Child,
    input: Option<ChildStdin>,
    port: u16,
    secret: String,
    started: Instant,
}
enum Status {
    Starting,
    Ready(Backend),
    Failed(String, Option<Backend>),
    Disconnected,
}
struct Supervisor(Mutex<Status>);
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ready {
    protocol: u8,
    port: u16,
    state: String,
}

fn request(port: u16, secret: &str, route: &str) -> Result<reqwest::blocking::Response, String> {
    Client::builder()
        .timeout(Duration::from_secs(2))
        .no_proxy()
        .redirect(Policy::none())
        .build()
        .map_err(|_| "local client setup failed".to_owned())?
        .get(format!("http://127.0.0.1:{port}/{route}"))
        .header("Host", format!("127.0.0.1:{port}"))
        .bearer_auth(secret)
        .send()
        .map_err(|_| "backend request failed".to_owned())?
        .error_for_status()
        .map_err(|_| "backend rejected request".to_owned())
}

// The child remains unreaped until all live members are gone. Since it is the
// setsid group leader, its PID/PGID cannot be reused while signals are sent.
fn process_state(pid: u32) -> Option<char> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    stat.rsplit_once(')')?.1.split_whitespace().next()?.chars().next()
}

fn group_has_live_members(pgid: u32) -> Result<bool, String> {
    let entries = fs::read_dir("/proc").map_err(|_| "cannot inspect sidecar process group")?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_string_lossy().parse::<u32>().ok() else { continue };
        let Ok(stat) = fs::read_to_string(entry.path().join("stat")) else { continue };
        let Some((_, rest)) = stat.rsplit_once(')') else { continue };
        let mut fields = rest.split_whitespace();
        let Some(state) = fields.next().and_then(|s| s.chars().next()) else { continue };
        let Some(group) = fields.nth(1).and_then(|s| s.parse::<u32>().ok()) else { continue };
        if group == pgid && state != 'Z' && state != 'X' {
            return Ok(true);
        }
        // pid is intentionally parsed above to restrict this scan to /proc/PID.
        let _ = pid;
    }
    Ok(false)
}

fn signal_group(pgid: u32, signal: i32) -> Result<(), String> {
    let result = unsafe { libc::kill(-(pgid as i32), signal) };
    if result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
        Ok(())
    } else {
        Err("could not signal sidecar process group".into())
    }
}

fn wait_group_empty(pgid: u32, timeout: Duration) -> Result<bool, String> {
    let until = Instant::now() + timeout;
    let mut consecutive_empty_scans = 0;
    loop {
        if !group_has_live_members(pgid)? {
            consecutive_empty_scans += 1;
            if consecutive_empty_scans >= 2 {
                return Ok(true);
            }
        } else {
            consecutive_empty_scans = 0;
        }
        if Instant::now() >= until {
            return Ok(false);
        }
        thread::sleep(Duration::from_millis(40));
    }
}

fn kill_group(child: &mut Child) -> Result<(), String> {
    let pgid = child.id(); // Keep Child unreaped until all group signalling is complete.
    signal_group(pgid, libc::SIGTERM)?;
    if !wait_group_empty(pgid, Duration::from_secs(2))? {
        signal_group(pgid, libc::SIGKILL)?;
        if !wait_group_empty(pgid, Duration::from_secs(3))? {
            return Err("sidecar process group did not stop".into());
        }
    }
    child.wait().map_err(|_| "could not reap sidecar process")?;
    Ok(())
}

fn stop(backend: &mut Backend) -> Result<(), String> {
    backend.input.take(); // EOF is the graceful shutdown signal.
    if !wait_group_empty(backend.child.id(), Duration::from_secs(5))? {
        kill_group(&mut backend.child)?;
        return Ok(());
    }
    backend.child.wait().map_err(|_| "could not reap sidecar process")?;
    Ok(())
}

fn child_exited(child: &Child) -> bool {
    matches!(process_state(child.id()), None | Some('Z' | 'X'))
}

fn child_setup(child: &mut Child) -> Result<(ChildStdin, u16, String), String> {
    let mut random = [0_u8; 32];
    fill(&mut random).map_err(|_| "secret generation failed")?;
    let secret: String = random.iter().map(|b| format!("{b:02x}")).collect();
    let mut input = child.stdin.take().ok_or("sidecar stdin unavailable")?;
    writeln!(input, "{{\"secret\":\"{secret}\"}}").map_err(|_| "startup channel failed")?;
    input.flush().map_err(|_| "startup channel failed")?;
    let stdout = child.stdout.take().ok_or("sidecar stdout unavailable")?;
    let (sender, receiver) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let mut reader = BufReader::new(stdout).take(4097);
        let mut bytes = Vec::new();
        let outcome = reader.read_until(b'\n', &mut bytes).map(|_| bytes);
        let _ = sender.send(outcome);
    });
    let bytes = receiver
        .recv_timeout(Duration::from_secs(12))
        .map_err(|_| "sidecar startup timeout")?
        .map_err(|_| "readiness channel failed")?;
    if bytes.len() > 4096 || !bytes.ends_with(b"\n") {
        return Err("malformed readiness handshake".into());
    }
    let ready: Ready = serde_json::from_slice(&bytes).map_err(|_| "malformed readiness handshake")?;
    if ready.protocol != 1 || ready.state != "ready" || ready.port == 0 {
        return Err("invalid readiness handshake".into());
    }
    let confirmation: serde_json::Value = request(ready.port, &secret, "ready")?
        .json()
        .map_err(|_| "invalid readiness response")?;
    if confirmation != serde_json::json!({"ready":true}) {
        return Err("invalid readiness confirmation".into());
    }
    Ok((input, ready.port, secret))
}

type StartFailure = (String, Option<Backend>);

fn start_failure(message: &str) -> StartFailure {
    (message.into(), None)
}

fn start<R: tauri::Runtime>(app: &tauri::AppHandle<R>) -> Result<Backend, StartFailure> {
    let fault = std::env::var("PHASE4D_FAULT").unwrap_or_default();
    if fault == "missing" {
        return Err(start_failure("packaged sidecar missing"));
    }
    let exe = std::env::current_exe().map_err(|_| start_failure("desktop path unavailable"))?;
    let resource = app.path().resource_dir().map_err(|_| start_failure("resource path unavailable"))?;
    let candidates = [
        exe.parent().unwrap().join(SIDECAR),
        resource.join(SIDECAR),
        resource.join("binaries").join(SIDECAR),
    ];
    let path = candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| start_failure("packaged sidecar missing"))?;
    let mut command = Command::new(path);
    if matches!(fault.as_str(), "malformed" | "startup" | "crash") {
        command.arg(format!("--fault-{fault}"));
    }
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = command.spawn().map_err(|_| start_failure("sidecar launch failed"))?;
    match child_setup(&mut child) {
        Ok((input, port, secret)) => Ok(Backend {
            child,
            input: Some(input),
            port,
            secret,
            started: Instant::now(),
        }),
        Err(error) => {
            drop(child.stdin.take());
            let mut backend = Backend {
                child,
                input: None,
                port: 0,
                secret: String::new(),
                started: Instant::now(),
            };
            match kill_group(&mut backend.child) {
                Ok(()) => Err((error, None)),
                Err(cleanup) => Err((format!("{error}; cleanup pending: {cleanup}"), Some(backend))),
            }
        }
    }
}

fn failed_from_backend(message: &str, mut backend: Backend) -> Status {
    match kill_group(&mut backend.child) {
        Ok(()) => Status::Failed(message.into(), None),
        Err(error) => Status::Failed(format!("{message}; cleanup pending: {error}"), Some(backend)),
    }
}

#[tauri::command]
fn backend_status(state: State<'_, Supervisor>) -> serde_json::Value {
    let Ok(mut guard) = state.0.lock() else {
        return serde_json::json!({"state":"failed","message":"supervisor unavailable"});
    };
    if matches!(&*guard, Status::Ready(b) if child_exited(&b.child)) {
        if let Status::Ready(backend) = std::mem::replace(&mut *guard, Status::Starting) {
            *guard = failed_from_backend("backend exited unexpectedly", backend);
        }
    }
    match &*guard {
        Status::Ready(b) => serde_json::json!({"state":"ready","uptime_ms":b.started.elapsed().as_millis()}),
        Status::Starting => serde_json::json!({"state":"starting"}),
        Status::Failed(message, _) => serde_json::json!({"state":"failed","message":message}),
        Status::Disconnected => serde_json::json!({"state":"disconnected"}),
    }
}

#[tauri::command]
fn get_synthetic_data(state: State<'_, Supervisor>) -> Result<serde_json::Value, String> {
    let mut guard = state.0.lock().map_err(|_| "supervisor unavailable")?;
    if matches!(&*guard, Status::Ready(b) if child_exited(&b.child)) {
        if let Status::Ready(backend) = std::mem::replace(&mut *guard, Status::Starting) {
            *guard = failed_from_backend("backend exited unexpectedly", backend);
        }
        return Err("backend exited unexpectedly".into());
    }
    let Status::Ready(b) = &mut *guard else {
        return Err("backend unavailable".into());
    };
    let data: serde_json::Value = request(b.port, &b.secret, "synthetic")?
        .json()
        .map_err(|_| "invalid backend response")?;
    if data != serde_json::json!({"message":"synthetic sidecar response","data":{"sample":"offline-demo","count":3}}) {
        return Err("unexpected backend response".into());
    }
    Ok(data)
}

#[tauri::command]
fn stop_backend(state: State<'_, Supervisor>) -> Result<(), String> {
    let mut guard = state.0.lock().map_err(|_| "supervisor unavailable")?;
    let prior = std::mem::replace(&mut *guard, Status::Disconnected);
    let backend = match prior {
        Status::Ready(backend) | Status::Failed(_, Some(backend)) => Some(backend),
        _ => None,
    };
    if let Some(mut backend) = backend {
        if let Err(error) = stop(&mut backend) {
            *guard = Status::Failed(format!("shutdown cleanup pending: {error}"), Some(backend));
            return Err(error);
        }
    }
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .manage(Supervisor(Mutex::new(Status::Starting)))
        .invoke_handler(tauri::generate_handler![backend_status, get_synthetic_data, stop_backend])
        .setup(|app| {
            let status = match start(app.handle()) {
                Ok(b) => Status::Ready(b),
                Err((e, backend)) => Status::Failed(e, backend),
            };
            eprintln!(
                "phase4d setup status: {}",
                match &status {
                    Status::Ready(_) => "ready",
                    Status::Failed(_, _) => "failed",
                    Status::Starting => "starting",
                    Status::Disconnected => "disconnected",
                }
            );
            *app.state::<Supervisor>().0.lock().unwrap() = status;
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                eprintln!("phase4d close requested");
                let _ = stop_backend(window.state::<Supervisor>());
            }
        })
        .run(tauri::generate_context!())
        .expect("desktop runtime failed");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleanup_signals_descendants_after_group_leader_exits() {
        let mut command = Command::new("/bin/sh");
        command
            .arg("-c")
            .arg("sleep 30 & echo $!; exit 0")
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        unsafe {
            command.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = command.spawn().expect("spawn process group");
        let pgid = child.id();
        let mut descendant = String::new();
        BufReader::new(child.stdout.take().expect("stdout"))
            .read_line(&mut descendant)
            .expect("read descendant pid");
        let descendant = descendant.trim().parse::<u32>().expect("numeric pid");
        let deadline = Instant::now() + Duration::from_secs(2);
        while process_state(child.id()) != Some('Z') && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(process_state(child.id()), Some('Z'), "leader did not exit first");
        kill_group(&mut child).expect("cleanup owned process group");
        let descendant_state = process_state(descendant);
        if let Some(state) = descendant_state {
            assert!(matches!(state, 'Z' | 'X'), "descendant remained live in PGID {pgid}");
        }
    }
}
