#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

case "${1:-}" in
  -h|--help)
    printf '%s\n' 'Usage: install-update.sh [--check]' 'Build and install bin/pdfexplore-rust locally without replacing the Python application.' 'On Linux this also writes a launcher, pdfexplore-rust.desktop, for the application menu and dock.'
    exit 0 ;;
  ''|--check) ;;
  *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
esac
command -v cargo >/dev/null || { echo 'Install the Rust toolchain first.' >&2; exit 1; }
if [[ "${1:-}" == --check ]]; then
  cargo check --locked --all-targets
  exit 0
fi
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
cargo test --locked --lib --bins --tests
cargo build --locked --release
mkdir -p "$ROOT/bin"
temporary="$(mktemp "$ROOT/bin/.pdfexplore-rust.XXXXXXXX")"
trap 'rm -f -- "$temporary"' EXIT
install -m 755 "$CARGO_TARGET_DIR/release/pdfexplore-rust" "$temporary"
mv -f -- "$temporary" "$ROOT/bin/pdfexplore-rust"
printf 'Executable: %s\n' "$ROOT/bin/pdfexplore-rust"

# StartupWMClass must equal WINDOW_ID in src/main.rs: the dock uses it to put the
# window under this launcher instead of the Python application's.
if [[ "$(uname -s)" == Linux ]]; then
  applications="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  launcher="$applications/pdfexplore-rust.desktop"
  program="$ROOT/bin/pdfexplore-rust"
  # Characters with a meaning inside a quoted Exec argument.
  program="$(sed -e 's/[\\"`$]/\\\\&/g' -e 's/%/%%/g' <<<"$program")"
  mkdir -p "$applications"
  cat >"$launcher" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=pdfexplore (Rust)
GenericName=PDF Explorer
Comment=Browse and preview PDF files with persistent highlights and views
Exec="$program" %f
Icon=$(cd -- "$ROOT/.." && pwd)/pdfexplore/pdfexplore-icon.png
StartupWMClass=pdfexplore-rust
Terminal=false
StartupNotify=false
Categories=Utility;Office;Viewer;
Keywords=pdf;preview;viewer;highlight;
EOF
  printf 'Launcher: %s\n' "$launcher"
fi
