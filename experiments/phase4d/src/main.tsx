import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { invoke } from "@tauri-apps/api/core";
import "./style.css";

type State = { state: string; message?: string };
type Reply = { message: string; data: { sample: string; count: number } };

function App() {
  const [state, setState] = useState<State>({ state: "starting" });
  const [reply, setReply] = useState<Reply | null>(null);
  const [error, setError] = useState("");
  async function refresh() {
    try { setState(await invoke<State>("backend_status")); }
    catch (e) { setState({ state: "failed", message: String(e) }); }
  }
  useEffect(() => { void refresh(); const timer = setInterval(() => void refresh(), 1000); return () => clearInterval(timer); }, []);
  async function fetchData() {
    setError("");
    try { setReply(await invoke<Reply>("get_synthetic_data")); }
    catch (e) { setError(String(e)); }
  }
  async function stop() {
    try { await invoke("stop_backend"); setReply(null); await refresh(); }
    catch (e) { setError(String(e)); }
  }
  return <main>
    <h1>Desktop sidecar feasibility</h1>
    <p>Backend: <strong data-state={state.state}>{state.state}</strong>{state.message ? ` — ${state.message}` : ""}</p>
    <button disabled={state.state !== "ready"} onClick={() => void fetchData()}>Fetch authenticated sample</button>
    <button onClick={() => void stop()}>Stop backend</button>
    {reply && <pre>{JSON.stringify(reply, null, 2)}</pre>}
    {error && <p role="alert">{error}</p>}
  </main>;
}

createRoot(document.getElementById("root")!).render(<App />);
