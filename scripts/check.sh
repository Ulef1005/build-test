#!/usr/bin/env bash
# The gate: all tests, offline. Tests that need the parts library, Chrome or private models skip when they are missing.
set -euo pipefail
cd "$(dirname "$0")/.."
env -u OPENROUTER_API_KEY "${APP_VENV:-.venv}/bin/python" -m pytest -q
