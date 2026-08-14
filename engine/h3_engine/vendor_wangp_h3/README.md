# Vendored WanGP H3 Runtime

This directory is an audited source subset of WanGP/Wan2GP commit
`82d70aba1fba90f4abb3f410146594ac8aa28e60`. It contains only the MiniMax H3
model/pipeline implementation and the MMGP support files reached by that
pipeline.

The WanGP application entry point, `wgp.py`, `shared.api`, Gradio, ComfyUI,
plugins, download UI, and post-processing stacks are intentionally absent.
H3 Studio performs model resolution, media preprocessing, progress reporting,
cancellation, and FFmpeg muxing itself.

Local hardening changes:

- checkpoint export is unsupported and never imports the WanGP application;
- reference-video paths must be decoded by H3 Studio before entering the model;
- package initializers do not register WanGP model families or UI handlers.
- `MiniMaxH3Pipeline.generate()` exposes `video_guide3` and `audio_guide3`.
  The pinned transformer and packing code already accepts variable-length
  reference lists; this audited adapter patch removes only the two-slot entry
  restriction and enforces the official 9-image, 3-video, 3-audio, 12-file
  limits.

See `LICENSE.wangp.txt` for the upstream WanGP license. Individual MiniMax and
Hugging Face derived files retain their original copyright headers.
