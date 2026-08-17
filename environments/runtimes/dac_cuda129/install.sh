#!/usr/bin/env bash
set -euo pipefail

: "${WORKSPACE_RUNTIME_PYTHON:?common installer must set WORKSPACE_RUNTIME_PYTHON}"
: "${PIP_CONSTRAINT:?common installer must export the runtime constraint}"
