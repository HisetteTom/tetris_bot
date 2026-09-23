#!/usr/bin/env bash
# Profile the placement hot path under the current power profile.
# Usage: scripts/profile.sh [--level N] [--cap N] [--seeds N]
set -euo pipefail
cd "$(dirname "$0")/.."

echo "power: $(cat /sys/firmware/acpi/platform_profile 2>/dev/null || powerprofilesctl get 2>/dev/null || echo unknown)"
echo "profile: release (fat LTO)"

# Flamegraph needs symbols; don't bloat the normal release build. Rebuild is a no-op
# once baked, but flip this off if you care about binary size.
export CARGO_PROFILE_RELEASE_DEBUG=true

LEVEL=30
CAP=200
SEEDS=3
while [[ $# -gt 0 ]]; do
  case "$1" in
    --level) LEVEL="$2"; shift 2 ;;
    --cap) CAP="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

ARGS=(--level "$LEVEL" --cap "$CAP" --seeds "$SEEDS")
if [[ -f checkpoints/best.bin ]]; then
  ARGS+=(--checkpoint checkpoints/best.bin)
fi

if ! command -v perf >/dev/null 2>&1; then
  echo "perf not found; install with: sudo pacman -S perf" >&2
  exit 1
fi
if command -v cargo-flamegraph >/dev/null 2>&1; then
  echo "running cargo flamegraph..."
  cargo flamegraph -p ai-agent --bin validate -- "${ARGS[@]}"
  echo "wrote flamegraph.svg"
else
  echo "cargo-flamegraph not found; install with: cargo install flamegraph" >&2
  exit 1
fi
