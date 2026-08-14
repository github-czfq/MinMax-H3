MiniMax H3 Studio Portable 0.5.0-beta.1
========================================

Run H3-Studio.exe or Start-H3-Studio.cmd. Direct EXE launch automatically opens
the portable detailed-log launcher. Keep that log window open while the Studio
is running; closing it also closes the Studio and its backend. The launcher uses
this package's embedded CPython 3.11.14, FFmpeg and FFprobe and never falls back
to software installed elsewhere on the computer.

All writable state is below data\:

  data\state       database and migrations
  data\models      application-managed model files
  data\cache       Hugging Face, Torch and application caches
  data\logs        sidecar and diagnostics logs
  data\backups     database and migration backups
  data\crash-reports

Generated project media is easy to find below outputs\:

  outputs\projects\<project>\shots\<shot>\jobs\<job>

Model weights are not included. On first use, open the Models page and choose
an existing ComfyUI models folder. The Studio discovers compatible diffusion
models, VAEs, LoRAs and text encoders there and reads them in place; it does not
copy those weights into this portable folder. If the selected ComfyUI models
folder does not yet contain one of the standard categories, create that folder
there and place the model files in it before refreshing the Models page.

Moving this complete folder to another drive or computer preserves managed
paths and project history. Do not move files out of outputs manually;
use project export or the storage migration tools.

Before first use, read licenses\EULA.txt,
licenses\APPLICABLE-REGION-NOTICE.txt and the upstream license files.

Runtime check:

  .\tools\Test-PortableRuntime.ps1 -RequireInference -RequireCuda -ProbeBackend

This independent integration is not an official MiniMax application.
