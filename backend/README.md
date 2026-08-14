# H3 Studio backend

Local-only FastAPI sidecar for H3 Studio. It owns authentication, model
discovery, prompt compilation, the persistent job queue, and the adapter
boundary to the GPU engine. It never imports or modifies ComfyUI.

Run from the repository root:

```powershell
python -m backend.h3studio_backend --port 0
```

The process prints a single `H3_STUDIO_READY` JSON record containing the
selected loopback port and bearer token. The desktop shell should read that
record and use the token for every HTTP request and WebSocket connection.

Core routes are under `/v1`: health, capabilities, diagnostics, model scan,
prompt compilation, persistent jobs, and WebSocket events. Storyboard images
can be split with `POST /v1/assets/grid-split`; its outputs always stay under
the managed data directory.

Director API settings use authenticated `GET`, `PUT`, and `DELETE`
`/v1/settings/director` routes plus `POST /v1/settings/director/test`.
Only the enabled state, base URL, and model name are written under the managed
data directory. The API key is stored by Python keyring in Windows Credential
Manager under the service name `MiniMax H3 Studio`, and is never returned by
the API. Prompt compilation remains offline unless that saved provider is
enabled or an authenticated caller explicitly requests an OpenAI-compatible
provider.

Useful environment variables:

- `H3_STUDIO_DATA_DIR`: database, logs, downloads, and generated outputs.
- `H3_STUDIO_TOKEN`: fixed development token. Production should let the
  launcher generate a fresh token for every process.
- `H3_ENGINE_ADAPTER`: engine factory, default `h3_engine:create_engine`.
- `H3_MODEL_ROOTS`: semicolon-separated, read-only model search paths.
- `H3_PROMPT_TEMPLATE`: local deterministic prompt-guide path.
