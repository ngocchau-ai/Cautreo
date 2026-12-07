#!/usr/bin/env bash
# Local quality gate. Must be green before any commit.
set -euo pipefail
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python bench/check_results.py >/dev/null
