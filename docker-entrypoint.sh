#!/bin/sh
# Copy the shipped configs, golden set, labels and reports into /work without overwriting
# anything already there, so edits and results in the volume survive upgrades.
set -e
cp -R -n /opt/ragjury/. /work/ 2>/dev/null || true
exec ragjury "$@"
