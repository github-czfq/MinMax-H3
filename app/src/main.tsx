import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./styles.css";

// Browser-only loopback testing uses a fixed local endpoint. Packaged Tauri
// builds receive a per-launch endpoint and token from the desktop bootstrap.
const loopbackPreview = ["127.0.0.1", "localhost"].includes(window.location.hostname)
  && window.location.port === "1420";
if ((import.meta.env.DEV || loopbackPreview) && !window.__H3_BOOTSTRAP__) {
  window.__H3_BOOTSTRAP__ = {
    apiBase: import.meta.env.VITE_H3_API_BASE || "http://127.0.0.1:8000",
    token: import.meta.env.VITE_H3_TOKEN || "h3-local-dev",
  };
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
