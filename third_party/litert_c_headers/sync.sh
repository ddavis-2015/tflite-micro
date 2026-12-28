#!/usr/bin/env bash
# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
#
# Syncs the minimal LiteRT opaque custom kernel API headers, and the C++ op
# resolver headers used to register the kernels, from upstream LiteRT into
# third_party/litert_c_headers.
#
# Usage:
#   ./third_party/litert_c_headers/sync.sh [--commit <git-ref>] [--litert-dir <path>]

set -euo pipefail

# Default pinned LiteRT release (v2.5.0).
DEFAULT_LITERT_COMMIT="e12b78b3e474e4e6f35cb9d15258d3f4b6d9c765"
LITERT_COMMIT="${DEFAULT_LITERT_COMMIT}"
LITERT_COMMIT_EXPLICIT=0
LITERT_DIR=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [--commit <git-ref>] [--litert-dir <path>]

Options:
  --commit <git-ref>    LiteRT commit SHA, tag, or branch to sync from
                        (default: ${DEFAULT_LITERT_COMMIT} / v2.5.0).
  --litert-dir <path>   Local LiteRT git checkout to read files from instead
                        of downloading from GitHub.
  -h, --help            Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --commit)
      LITERT_COMMIT="$2"
      LITERT_COMMIT_EXPLICIT=1
      shift 2
      ;;
    --litert-dir)
      LITERT_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

DEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The include closure of tflite/c/c_api_opaque.h, tflite/c/common.h and
# tflite/mutable_op_resolver.h, except for tflite/util.h and
# tflite/schema/schema_generated.h (see README.md). All files keep their exact
# upstream paths and are copied verbatim.
HEADERS=(
  "tflite/builtin_ops.h"
  "tflite/c/c_api_opaque.h"
  "tflite/c/common.h"
  "tflite/converter/core/api/error_reporter.h"
  "tflite/converter/core/c/tflite_types.h"
  "tflite/core/api/error_reporter.h"
  "tflite/core/api/op_resolver.h"
  "tflite/core/async/c/types.h"
  "tflite/core/c/c_api.h"
  "tflite/core/c/c_api_opaque.h"
  "tflite/core/c/c_api_types.h"
  "tflite/core/c/common.h"
  "tflite/core/c/operator.h"
  "tflite/mutable_op_resolver.h"
)

rm -rf "${DEST_DIR}/tflite"

fetch_file() {
  local src="$1"
  local dst="${DEST_DIR}/${src}"
  mkdir -p "$(dirname "${dst}")"

  if [[ -n "${LITERT_DIR}" ]]; then
    if [[ "${LITERT_COMMIT_EXPLICIT}" -eq 1 ]]; then
      git -C "${LITERT_DIR}" show "${LITERT_COMMIT}:${src}" > "${dst}"
    else
      cp "${LITERT_DIR}/${src}" "${dst}"
    fi
  else
    local url="https://raw.githubusercontent.com/google-ai-edge/LiteRT/${LITERT_COMMIT}/${src}"
    curl -fsSL "${url}" -o "${dst}"
  fi
}

for hdr in "${HEADERS[@]}"; do
  fetch_file "${hdr}"
done

if [[ -n "${LITERT_DIR}" && "${LITERT_COMMIT_EXPLICIT}" -eq 0 ]]; then
  RESOLVED_REF="$(git -C "${LITERT_DIR}" rev-parse HEAD 2>/dev/null || echo "working-tree")"
  echo "Synced ${#HEADERS[@]} LiteRT C headers from ${LITERT_DIR} (${RESOLVED_REF})."
else
  echo "Synced ${#HEADERS[@]} LiteRT C headers at ${LITERT_COMMIT}."
fi
