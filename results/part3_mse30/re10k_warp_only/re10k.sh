#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
unset http_proxy https_proxy all_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY FTP_PROXY
export NO_PROXY='*' no_proxy='*'
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$root/env/bin:$CUDA_HOME/bin:$PATH"
export TORCH_HOME="$root/weights/torch_cache"
export TORCH_EXTENSIONS_DIR="$root/cache/torch_extensions"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
mkdir -p "$TORCH_EXTENSIONS_DIR"
exec "$root/env/bin/python" "$root/prepare_re10k.py" "$@"
