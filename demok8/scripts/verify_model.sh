#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

FASTTEXT_BIN="${ROOT_DIR}/gofasttext/fasttext"
MODEL_PATH="${MODEL_PATH:-models/k8s_helm_aks.bin}"
VALID_FILE="${VALID_FILE:-data/k8s_helm_aks.valid}"
TEST_FILE="${TEST_FILE:-data/k8s_helm_aks.test}"
VERIFY_CASES="${VERIFY_CASES:-samples/verification_cases.tsv}"
CLI_SCRIPT="${ROOT_DIR}/k8s-debug.sh"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -m|--model)
      MODEL_PATH="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: ./scripts/verify_model.sh [--model <path>]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

banner() {
  echo ""
  echo "======================================================================"
  echo "  $1"
  echo "======================================================================"
}

if [[ ! -x "${FASTTEXT_BIN}" ]]; then
  echo "[ERROR] Missing ${FASTTEXT_BIN}. Run ./scripts/build.sh first." >&2
  exit 1
fi
if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "[ERROR] Missing ${MODEL_PATH}. Run ./scripts/train.sh first." >&2
  exit 1
fi

banner "Step 1/4: Model Binary Inspection (fasttext dump)"
MODEL_SIZE="$(ls -lh "${MODEL_PATH}" | awk '{print $5}')"
echo "[INFO] Model path : ${MODEL_PATH} (${MODEL_SIZE})"
"${FASTTEXT_BIN}" dump "${MODEL_PATH}" args | sed 's/^/  /'

banner "Step 2/4: Unseen Validation & Held-Out Test Metrics (fasttext test)"
echo "[INFO] Validation set (${VALID_FILE}):"
"${FASTTEXT_BIN}" test "${MODEL_PATH}" "${VALID_FILE}"
echo ""
echo "[INFO] Held-out Test set (${TEST_FILE}) Top-1:"
TEST_OUT="$("${FASTTEXT_BIN}" test "${MODEL_PATH}" "${TEST_FILE}")"
echo "${TEST_OUT}"
echo ""
echo "[INFO] Held-out Test set (${TEST_FILE}) Top-3:"
"${FASTTEXT_BIN}" test "${MODEL_PATH}" "${TEST_FILE}" 3

P_AT_1="$(printf '%s\n' "${TEST_OUT}" | awk '/^P@1/{print $2}')"

banner "Step 3/4: Per-Label Precision, Recall & F1-Score (fasttext test-label)"
"${FASTTEXT_BIN}" test-label "${MODEL_PATH}" "${TEST_FILE}"

banner "Step 4/4: End-to-End Shell CLI & Command Playbook Verification"
PASS=0
TOTAL=0

while IFS=$'\t' read -r expected_label expected_tool query_text || [[ -n "${expected_label}" ]]; do
  [[ -z "${expected_label}" || "${expected_label}" == \#* ]] && continue
  TOTAL=$(( TOTAL + 1 ))

  json_res="$("${CLI_SCRIPT}" --model "${MODEL_PATH}" --json --query "${query_text}")"
  pred_label="$(printf '%s' "${json_res}" | sed -n 's/.*"label":"\([^"]*\)".*/\1/p')"
  pred_tool="$(printf '%s' "${json_res}" | sed -n 's/.*"tool":"\([^"]*\)".*/\1/p')"
  pred_conf="$(printf '%s' "${json_res}" | sed -n 's/.*"confidence":\([0-9.]*\).*/\1/p')"
  ident_cmd="$(printf '%s' "${json_res}" | sed -n 's/.*"identify_cmd":"\([^"]*\)".*/\1/p')"
  log_cmd="$(printf '%s' "${json_res}" | sed -n 's/.*"log_cmd":"\([^"]*\)".*/\1/p')"

  if [[ "${pred_label}" == "${expected_label}" && "${pred_tool}" == "${expected_tool}" && -n "${ident_cmd}" && -n "${log_cmd}" ]]; then
    PASS=$(( PASS + 1 ))
    printf "  [PASS %02d] %-34s (conf=%s, tool=%s)\n" "${TOTAL}" "${pred_label#__label__}" "${pred_conf}" "${pred_tool}"
  else
    printf "  [FAIL %02d] expected=%s (%s), got=%s (%s, conf=%s)\n" \
      "${TOTAL}" "${expected_label}" "${expected_tool}" "${pred_label}" "${pred_tool}" "${pred_conf}"
    printf "            query: %s\n" "${query_text}"
  fi
done < "${VERIFY_CASES}"

echo ""
echo "======================================================================"
echo "  Verification Scorecard"
echo "======================================================================"
echo "  Held-out Test P@1 (144 unseen examples) : ${P_AT_1}"
echo "  End-to-End CLI Cases (label + commands) : ${PASS}/${TOTAL}"

awk -v p1="${P_AT_1}" -v pass="${PASS}" -v tot="${TOTAL}" '
  BEGIN {
    cli_rate = (tot > 0 ? pass / tot : 0)
    if (p1 + 0 < 0.90) {
      printf "[FAIL] Held-out Test P@1 (%.3f) is below required 0.90 threshold.\n", p1
      exit 1
    }
    if (cli_rate < 0.95) {
      printf "[FAIL] End-to-End CLI pass rate (%d/%d = %.1f%%) is below required 95%% threshold.\n", pass, tot, cli_rate * 100
      exit 1
    }
    printf "[SUCCESS] All model & CLI verification checks PASSED!\n"
  }
'
