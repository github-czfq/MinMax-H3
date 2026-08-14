# H3 Studio Frontend

React/TypeScript production UI for the local MiniMax H3 Studio desktop app.

## Commands

```powershell
pnpm install
pnpm test
pnpm typecheck
pnpm build
pnpm dev
```

## Desktop Contract

Before the page loads, the Tauri shell injects:

```ts
window.__H3_BOOTSTRAP__ = {
  apiBase: "http://127.0.0.1:<random-port>",
  token: "<per-launch-bearer-token>",
};
```

The frontend uses the official Tauri 2 dialog plugin to obtain absolute media paths. The shell must register `tauri-plugin-dialog`, enable its `open` permission, and configure asset-protocol scope for user-selected media. Browser mode remains available for layout work, but browser-selected files intentionally cannot be submitted to the local inference API because browsers do not expose absolute paths.

The settings view manages the optional OpenAI-compatible director provider.
Its API key is write-only from the UI and is stored by the sidecar in Windows
Credential Manager. Remote prompt compilation sends prompt text, stable asset
labels, and text descriptions only; reference media and local paths stay on
the machine.
