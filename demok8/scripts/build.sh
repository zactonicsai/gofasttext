#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
GO_DIR="${ROOT_DIR}/gofasttext"
BINARY="${GO_DIR}/fasttext"

SKIP_TESTS=0
for arg in "$@"; do
  case "$arg" in
    --skip-tests) SKIP_TESTS=1 ;;
    -h|--help)
      echo "Usage: ./scripts/build.sh [--skip-tests]"
      echo "Builds gofasttext/fasttext and runs Go unit tests."
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

echo "======================================================================"
echo "  Building Pure-Go fastText Engine (gofasttext)"
echo "======================================================================"

cd "${GO_DIR}"
export GOCACHE="${GOCACHE:-/tmp/gofasttext-gocache}"

if [[ "${SKIP_TESTS}" -eq 0 ]]; then
  echo "[INFO] Running Go unit tests (go test -v ./...)..."
  go test -v ./...
fi

echo "[INFO] Compiling ${BINARY} from ./cmd/fasttext ..."
go build -mod=readonly -o "${BINARY}" ./cmd/fasttext

if [[ ! -x "${BINARY}" ]]; then
  echo "[ERROR] Expected executable binary at ${BINARY}" >&2
  exit 1
fi

SIZE_HUMAN="$(ls -lh "${BINARY}" | awk '{print $5}')"
echo "[INFO] Build succeeded: ${BINARY} (${SIZE_HUMAN})"
