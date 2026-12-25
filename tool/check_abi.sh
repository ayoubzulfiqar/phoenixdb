#!/usr/bin/env bash
# Install the active Rust toolchain's llvm-tools-preview component before use.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if command -v python3 >/dev/null 2>&1; then
  exec python3 "$script_dir/check_abi.py" "$@"
fi
exec python "$script_dir/check_abi.py" "$@"
