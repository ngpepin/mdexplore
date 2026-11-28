#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

case "${1:-}" in
  -h|--help)
    printf '%s\n' 'Usage: install-update.sh [--check]' 'Build and install bin/mdexplore-rust locally without replacing the Python application.'
    exit 0 ;;
  ''|--check) ;;
  *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
esac
command -v cargo >/dev/null || { echo 'Install the Rust toolchain first.' >&2; exit 1; }
if [[ "${1:-}" == --check ]]; then
  cargo check --locked --all-targets
  exit 0
fi
export CARGO_TARGET_DIR="$ROOT/target"
cargo test --locked --lib --bins --tests
cargo build --locked --release
mkdir -p "$ROOT/bin"
temporary="$(mktemp "$ROOT/bin/.mdexplore-rust.XXXXXXXX")"
trap 'rm -f -- "$temporary"' EXIT
install -m 755 "$CARGO_TARGET_DIR/release/mdexplore-rust" "$temporary"
mv -f -- "$temporary" "$ROOT/bin/mdexplore-rust"
printf 'Executable: %s\n' "$ROOT/bin/mdexplore-rust"