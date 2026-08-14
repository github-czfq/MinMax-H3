MiniMax H3 Studio Ref2VA Parity Model Package
==============================================

This archive is the default model package for the fixed H3 Studio workflow:
full Ref2VA INT8, the NVFP4 Qwen text encoder, both H3 VAEs, and the pinned
Ref2V LightX2V rank-20 adapter at the recommended 0.75 strength.

The archive is separate from the application installer and portable package.
Every weight is verified against model-package.manifest.json before packaging.
The full Ref2VA checkpoint may match either of the two explicitly pinned
size/SHA256 pairs in that manifest; it is always installed at H3 Studio's
canonical managed-model path.

Install by extracting the directory tree into the application's managed model
directory. No ComfyUI installation or ComfyUI model path is required.

Installed mode default:
  %LOCALAPPDATA%\MiniMax H3 Studio\models

Portable mode default:
  data\models

Configured download mirrors are transport accelerators only. File size,
safetensors structure and SHA256 validation remain authoritative.

Model use remains subject to the MiniMax H3 and LightX2V source terms.
