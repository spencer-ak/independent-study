#!/bin/bash
set -euo pipefail

export RUNTIME_NODE_MODULES="/Users/spencer/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
export CODEX_PRIMARY_RUNTIME_NODE_MODULES="$RUNTIME_NODE_MODULES"
export RUNTIME_BIN_DIR="/Users/spencer/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override"
export RUNTIME_PYTHON="/Users/spencer/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
export SKILL_DIR="/Users/spencer/.codex/plugins/cache/openai-primary-runtime/presentations/26.1005.12141/skills/presentations"
RUNTIME_NODE="/Users/spencer/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node"
BUILDER="/Users/spencer/Documents/ChatGPT/independentstudy/quantization-pilot/presentation/build.mjs"

exec "$RUNTIME_NODE" "$BUILDER"
