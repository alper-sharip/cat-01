#!/usr/bin/env bash
# Fetch the third-party files the page serves from its own folder (not committed: binaries).
#   @mujoco/mujoco 4.1.0 (Apache-2.0): mujoco.js + mujoco.wasm
#   three 0.147.0 (MIT): three.min.js + OrbitControls.js
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
(cd "$tmp" && npm pack -q @mujoco/mujoco@4.1.0 three@0.147.0 >/dev/null)
tar -xzf "$tmp"/mujoco-mujoco-4.1.0.tgz -C "$tmp" package/mujoco.js package/mujoco.wasm
cp "$tmp"/package/mujoco.js "$tmp"/package/mujoco.wasm .
rm -rf "$tmp"/package
tar -xzf "$tmp"/three-0.147.0.tgz -C "$tmp" package/build/three.min.js package/examples/js/controls/OrbitControls.js
cp "$tmp"/package/build/three.min.js "$tmp"/package/examples/js/controls/OrbitControls.js .
rm -rf "$tmp"
echo "vendor files ready in $(pwd)"
