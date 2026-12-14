#!/usr/bin/env bash
# Copy to .env and fill in your own values. NEVER commit real credentials.
export HCU_HOST="<hcu-login-host>"
export JUMP_HOST="<jump-host>"
export SSH_PORT=22
export SSH_USER="<your-account>"
# Prefer an SSH key; do not store passwords in the repository.
export SSH_KEY_PATH="$HOME/.ssh/id_rsa"
# Root of the extracted sglang source tree on the remote host.
export SGLANG_WORKDIR="$HOME/sglang_0523_das"
# Parent directory of SGLANG_WORKDIR (used by legacy scripts).
export REMOTE_WORKDIR="$HOME"
export OUTPUT_ROOT="$HOME/output"
export MODEL_ROOT="$HOME/models"
export SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"
export COMPILE_CACHE="$HOME/.cache/sglang_compile"
export SGLANG_CACHE_DIR="$COMPILE_CACHE"
