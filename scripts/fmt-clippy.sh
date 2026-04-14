#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> cargo fmt"
cargo fmt --all

echo "==> cargo clippy"
cargo clippy --workspace --all-targets -- -D warnings

echo "OK"
