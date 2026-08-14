MiniMax H3 Studio All-Modes Model Package
==========================================

This archive is separate from the application installer and portable package.
Every weight is verified against model-package.manifest.json before packaging.
It includes the exact full Ref2VA INT8 model for multimodal reference work, the
pruned FL2VA INT8 model for text, first-frame, last-frame and first/last-frame
work, the shared Qwen/VAE assets, and the verified ckpt500 quality, EMA ckpt850
fast, FL2VA rank-21 and Ref2V rank-20 LightX2V Turbo adapters. The grain-prone non-EMA T8 ckpt850
fallback and the pruned Ref2VA checkpoint are intentionally excluded.

Install by extracting the directory tree into the application's managed model
directory. The application may also scan read-only external model directories.

Installed mode default:
  %LOCALAPPDATA%\MiniMax H3 Studio\models

Portable mode default:
  data\models

Configured download mirrors are transport accelerators only. File size,
safetensors structure and SHA256 validation remain authoritative.

Model use remains subject to the MiniMax H3 model license and source terms.
