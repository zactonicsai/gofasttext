#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

FASTTEXT_BIN="${ROOT_DIR}/gofasttext/fasttext"
TRAIN_FILE="${TRAIN_FILE:-data/k8s_helm_aks.train}"
VALID_FILE="${VALID_FILE:-data/k8s_helm_aks.valid}"
CATALOG_FILE="${CATALOG_FILE:-data/issue_catalog.tsv}"
MODEL_DIR="${MODEL_DIR:-models}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-${MODEL_DIR}/k8s_helm_aks}"

# Tuned defaults for 24-class CLI error + natural-language classification
EPOCH="${EPOCH:-40}"
LR="${LR:-0.6}"
DIM="${DIM:-64}"
WORD_NGRAMS="${WORD_NGRAMS:-2}"
MINN="${MINN:-3}"
MAXN="${MAXN:-5}"
BUCKET="${BUCKET:-100000}"
MIN_COUNT="${MIN_COUNT:-1}"
THREAD="${THREAD:-1}"
SEED="${SEED:-42}"
LOSS="${LOSS:-softmax}"

AUTOTUNE=0
AUTOTUNE_DURATION=15
QUANTIZE=0

usage() {
  cat <<EOF
Usage: ./scripts/train.sh [options]

Options:
  --autotune [seconds]   Autotune hyperparameters against ${VALID_FILE} (default: 15s)
  --quantize             Also create a compressed quantized model (${OUTPUT_PREFIX}.ftz)
  -h, --help             Show this help message

Environment overrides:
  EPOCH (${EPOCH}), LR (${LR}), DIM (${DIM}), WORD_NGRAMS (${WORD_NGRAMS}),
  MINN (${MINN}), MAXN (${MAXN}), BUCKET (${BUCKET}), THREAD (${THREAD}), SEED (${SEED})
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --autotune)
      AUTOTUNE=1
      if [[ $# -gt 1 && "$2" =~ ^[0-9]+$ ]]; then
        AUTOTUNE_DURATION="$2"
        shift
      fi
      shift
      ;;
    --quantize)
      QUANTIZE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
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

banner "K8s + Helm + Azure AKS Debugger - fastText Model Training"

if [[ ! -x "${FASTTEXT_BIN}" ]]; then
  echo "[INFO] Binary ${FASTTEXT_BIN} not found; building now..."
  "${SCRIPT_DIR}/build.sh" --skip-tests
fi

if [[ ! -f "${TRAIN_FILE}" ]]; then
  echo "[INFO] Training file ${TRAIN_FILE} not found; generating datasets..."
  python3 "${SCRIPT_DIR}/generate_dataset.py"
fi

banner "Step 1/3: Dataset & Catalog Summary"
TRAIN_LINES="$(wc -l < "${TRAIN_FILE}" | tr -d ' ')"
VALID_LINES="$(wc -l < "${VALID_FILE}" | tr -d ' ')"
LABEL_COUNT="$(awk '{print $1}' "${TRAIN_FILE}" | sort -u | wc -l | tr -d ' ')"
CATALOG_COUNT="$(grep -v '^#' "${CATALOG_FILE}" | grep -c '^__label__' || true)"

echo "[INFO] Training examples   : ${TRAIN_LINES} (${TRAIN_FILE})"
echo "[INFO] Validation examples : ${VALID_LINES} (${VALID_FILE})"
echo "[INFO] Distinct labels     : ${LABEL_COUNT} (catalog entries: ${CATALOG_COUNT})"
echo "[INFO] Domain breakdown in catalog:"
awk -F'\t' '!/^#/ && NF>=3 {counts[$2]++} END {for (t in counts) printf "         - %-10s : %d issue classes\n", t, counts[t]}' "${CATALOG_FILE}" | sort

mkdir -p "${MODEL_DIR}"

banner "Step 2/3: Training Supervised fastText Classifier"
if [[ "${AUTOTUNE}" -eq 1 ]]; then
  echo "[INFO] Running hyperparameter autotuning (duration=${AUTOTUNE_DURATION}s)..."
  "${FASTTEXT_BIN}" supervised \
    -input "${TRAIN_FILE}" \
    -output "${OUTPUT_PREFIX}" \
    -autotune-validation "${VALID_FILE}" \
    -autotune-duration "${AUTOTUNE_DURATION}" \
    -thread "${THREAD}" \
    -seed "${SEED}"
else
  echo "[INFO] Hyperparameters: loss=${LOSS} epoch=${EPOCH} lr=${LR} dim=${DIM} wordNgrams=${WORD_NGRAMS} minn=${MINN} maxn=${MAXN} bucket=${BUCKET}"
  "${FASTTEXT_BIN}" supervised \
    -input "${TRAIN_FILE}" \
    -output "${OUTPUT_PREFIX}" \
    -loss "${LOSS}" \
    -epoch "${EPOCH}" \
    -lr "${LR}" \
    -dim "${DIM}" \
    -wordNgrams "${WORD_NGRAMS}" \
    -minn "${MINN}" \
    -maxn "${MAXN}" \
    -bucket "${BUCKET}" \
    -minCount "${MIN_COUNT}" \
    -thread "${THREAD}" \
    -seed "${SEED}"
fi

if [[ "${QUANTIZE}" -eq 1 ]]; then
  echo ""
  echo "[INFO] Quantizing trained model -> ${OUTPUT_PREFIX}.ftz ..."
  "${FASTTEXT_BIN}" quantize \
    -output "${OUTPUT_PREFIX}" \
    -input "${TRAIN_FILE}" \
    -qnorm \
    -retrain \
    -epoch 10 \
    -lr 0.2 \
    -cutoff 15000 \
    -dsub 2 \
    -thread "${THREAD}" \
    -seed "${SEED}"
fi

banner "Step 3/3: Validation Check & Saved Model Artifacts"
echo "[INFO] Validation set metrics (${VALID_FILE}):"
"${FASTTEXT_BIN}" test "${OUTPUT_PREFIX}.bin" "${VALID_FILE}"

for artifact in "${OUTPUT_PREFIX}.bin" "${OUTPUT_PREFIX}.vec" "${OUTPUT_PREFIX}.ftz"; do
  if [[ -f "${artifact}" ]]; then
    SIZE_HUMAN="$(ls -lh "${artifact}" | awk '{print $5}')"
    echo "[INFO] Artifact ready: ${artifact} (${SIZE_HUMAN})"
  fi
done

echo ""
echo "[INFO] Training complete! Next steps:"
echo "  1. Verify model & test metrics : ./scripts/verify_model.sh"
echo "  2. Diagnose a K8s/Helm/AKS bug : ./k8s-debug.sh \"Warning BackOff restarting failed container api\""
echo "  3. Triage sample inputs        : ./k8s-debug.sh --file samples/sample_inputs.txt"
