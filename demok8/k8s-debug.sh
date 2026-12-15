#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Allow calling from root (./k8s-debug.sh) or ./scripts/k8s_debug_cli.sh
if [[ -d "${SCRIPT_DIR}/gofasttext" ]]; then
  ROOT_DIR="${SCRIPT_DIR}"
else
  ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

FASTTEXT_BIN="${ROOT_DIR}/gofasttext/fasttext"
MODEL_PATH="${MODEL_PATH:-${ROOT_DIR}/models/k8s_helm_aks.bin}"
CATALOG_FILE="${CATALOG_FILE:-${ROOT_DIR}/data/issue_catalog.tsv}"

TOP_K=1
MODE=""
QUERY_TEXT=""
INPUT_FILE=""
LIST_FILTER="all"
SHOW_LABEL=""
JSON_OUT=0
AUTO_TRAIN=0

usage() {
  cat <<'EOF'
k8s-debug.sh — Kubernetes (kubectl), Helm, & Azure CLI AKS Troubleshooting CLI (powered by gofasttext)

Usage:
  ./k8s-debug.sh "<error message, log line, or symptom>"
  ./k8s-debug.sh [options]

Modes:
  -q, --query "<text>"       Classify a single error/problem and print identify & log commands
  -f, --file <path>          Classify each non-empty, non-comment line in a sample/log file
      --stdin                Classify each non-empty, non-comment line piped via stdin
  -i, --interactive          Start an interactive troubleshooting prompt
  -l, --list [domain]        List all common issues & commands (domain: all, kubectl, helm, az-aks)
      --show <label>         Show full diagnostic playbook for a specific label

Options:
  -k, --top <N>              Number of top candidate issues to display (default: 1)
  -m, --model <path>         Path to trained .bin or .ftz model (default: models/k8s_helm_aks.bin)
      --auto-train           Automatically build & train the model if it does not exist yet
      --json                 Emit structured JSON output for single/batch queries
  -h, --help                 Show this help message

Examples:
  ./k8s-debug.sh "Last State: Terminated Reason: OOMKilled Exit Code: 137"
  ./k8s-debug.sh "UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress"
  ./k8s-debug.sh "Failed to pull image mycorp.azurecr.io/api:v2 401 Unauthorized"
  ./k8s-debug.sh --top 2 "LoadBalancer external IP stuck on pending in AKS"
  ./k8s-debug.sh --file samples/sample_inputs.txt
  ./k8s-debug.sh --list az-aks
  ./k8s-debug.sh --interactive
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -q|--query)
      MODE="query"
      QUERY_TEXT="${2:-}"
      shift 2
      ;;
    -f|--file)
      MODE="file"
      INPUT_FILE="${2:-}"
      shift 2
      ;;
    --stdin)
      MODE="stdin"
      shift
      ;;
    -i|--interactive)
      MODE="interactive"
      shift
      ;;
    -l|--list)
      MODE="list"
      if [[ $# -gt 1 && ! "$2" =~ ^- ]]; then
        LIST_FILTER="$2"
        shift
      fi
      shift
      ;;
    --show)
      MODE="show"
      SHOW_LABEL="${2:-}"
      shift 2
      ;;
    -k|--top)
      TOP_K="${2:-1}"
      shift 2
      ;;
    -m|--model)
      MODEL_PATH="${2:-}"
      shift 2
      ;;
    --auto-train)
      AUTO_TRAIN=1
      shift
      ;;
    --json)
      JSON_OUT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "[ERROR] Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -z "${MODE}" ]]; then
        MODE="query"
        QUERY_TEXT="$*"
        break
      else
        echo "[ERROR] Unexpected argument: $1" >&2
        usage >&2
        exit 1
      fi
      ;;
  esac
done

if [[ -z "${MODE}" ]]; then
  usage
  exit 0
fi

if [[ ! -f "${CATALOG_FILE}" ]]; then
  echo "[ERROR] Issue catalog not found at ${CATALOG_FILE}" >&2
  exit 1
fi

list_catalog() {
  local filter="$1"
  echo "================================================================================"
  echo "  Common Kubernetes (kubectl), Helm, & Azure AKS Issues Catalog (filter: ${filter})"
  echo "================================================================================"
  awk -F'\t' -v filt="${filter}" '
    /^#/ || NF < 7 { next }
    {
      if (filt != "all" && tolower($2) != tolower(filt)) {
        if (!(tolower(filt) == "aks" && tolower($2) == "az-aks")) next
      }
      idx++
      lbl = $1
      sub(/^__label__/, "", lbl)
      printf "\n[%02d] %-32s (Tool: %s)\n", idx, lbl, $2
      printf "     Problem  : %s\n", $3
      printf "     Identify : %s\n", $5
      printf "     Logs     : %s\n", $6
    }
    END {
      if (idx == 0) {
        printf "\nNo entries matched filter \"%s\" (try: all, kubectl, helm, az-aks)\n", filt
      } else {
        printf "\nTotal listed: %d issue classes.\n", idx
      }
    }
  ' "${CATALOG_FILE}"
}

print_label_details() {
  local target="$1"
  local prob="${2:-}"
  local rank="${3:-1}"
  if [[ "${target}" != __label__* ]]; then
    target="__label__${target}"
  fi

  awk -F'\t' -v tgt="${target}" -v prob="${prob}" -v rank="${rank}" '
    /^#/ || NF < 7 { next }
    $1 == tgt {
      found = 1
      short = $1
      sub(/^__label__/, "", short)
      if (prob != "") {
        pct = sprintf("%.1f%%", prob * 100)
        printf "  Match #%s : %s  [%s | confidence: %s]\n", rank, $3, $2, pct
        printf "  Category : %s\n", short
      } else {
        printf "  Issue    : %s  [%s]\n", $3, $2
        printf "  Category : %s\n", short
      }
      printf "  Summary  : %s\n", $4
      printf "  Identify : %s\n", $5
      printf "  Log Cmd  : %s\n", $6
      printf "  Fix Hint : %s\n", $7
    }
    END {
      if (!found) {
        printf "  [WARN] Label %s not found in catalog.\n", tgt
        exit 2
      }
    }
  ' "${CATALOG_FILE}"
}

if [[ "${MODE}" == "list" ]]; then
  list_catalog "${LIST_FILTER}"
  exit 0
fi

if [[ "${MODE}" == "show" ]]; then
  echo "================================================================================"
  print_label_details "${SHOW_LABEL}" "" "1"
  echo "================================================================================"
  exit 0
fi

ensure_engine_and_model() {
  if [[ ! -x "${FASTTEXT_BIN}" ]]; then
    if [[ "${AUTO_TRAIN}" -eq 1 ]]; then
      "${ROOT_DIR}/scripts/build.sh" --skip-tests
    else
      echo "[ERROR] gofasttext binary not found at ${FASTTEXT_BIN}" >&2
      echo "        Run ./scripts/build.sh (or pass --auto-train)." >&2
      exit 1
    fi
  fi
  if [[ ! -f "${MODEL_PATH}" ]]; then
    if [[ "${AUTO_TRAIN}" -eq 1 ]]; then
      "${ROOT_DIR}/scripts/train.sh"
    else
      echo "[ERROR] Trained fastText model not found at ${MODEL_PATH}" >&2
      echo "        Run ./scripts/train.sh (or pass --auto-train)." >&2
      exit 1
    fi
  fi
}

ensure_engine_and_model

# Normalize punctuation gently while keeping meaningful tokens (401, 137, azurecr.io, --atomic, etc.)
normalize_query() {
  printf '%s' "$1" | tr '\t\r\n' '   ' | sed -E 's/[":;,()\[\]{}<>]/ /g; s/  +/ /g; s/^ +//; s/ +$//'
}

diagnose_one() {
  local raw_input="$1"
  local cleaned
  cleaned="$(normalize_query "${raw_input}")"
  if [[ -z "${cleaned}" ]]; then
    return 0
  fi

  # Request at least 3 probabilities from gofasttext so we can display runner-up scores
  local fetch_k="${TOP_K}"
  if [[ "${fetch_k}" -lt 3 ]]; then
    fetch_k=3
  fi

  local pred_line
  pred_line="$(printf '%s\n' "${cleaned}" | "${FASTTEXT_BIN}" predict-prob "${MODEL_PATH}" - "${fetch_k}")"

  if [[ "${JSON_OUT}" -eq 1 ]]; then
    awk -F'\t' -v q="${raw_input}" -v pline="${pred_line}" '
      function esc(s) {
        gsub(/\\/, "\\\\", s)
        gsub(/"/, "\\\"", s)
        return s
      }
      /^#/ || NF < 7 { next }
      {
        tool[$1] = $2; title[$1] = $3; summary[$1] = $4
        ident[$1] = $5; logc[$1] = $6; hint[$1] = $7
      }
      END {
        n = split(pline, toks, " ")
        top_lbl = toks[1]; top_p = (n >= 2 ? toks[2] + 0 : 0)
        printf "{\"query\":\"%s\",\"label\":\"%s\",\"confidence\":%.4f,\"tool\":\"%s\",\"title\":\"%s\",\"identify_cmd\":\"%s\",\"log_cmd\":\"%s\",\"fix_hint\":\"%s\"}\n",
          esc(q), esc(top_lbl), top_p, esc(tool[top_lbl]), esc(title[top_lbl]),
          esc(ident[top_lbl]), esc(logc[top_lbl]), esc(hint[top_lbl])
      }
    ' "${CATALOG_FILE}"
    return 0
  fi

  echo "--------------------------------------------------------------------------------"
  echo "  Query    : ${raw_input}"
  echo "--------------------------------------------------------------------------------"

  # Parse space-separated "<label1> <prob1> <label2> <prob2> ..."
  # shellcheck disable=SC2206
  local tokens=( ${pred_line} )
  local total_pairs=$(( ${#tokens[@]} / 2 ))
  local display_k="${TOP_K}"
  if [[ "${display_k}" -gt "${total_pairs}" ]]; then
    display_k="${total_pairs}"
  fi

  local r=1
  while [[ "${r}" -le "${display_k}" ]]; do
    local lbl_idx=$(( (r - 1) * 2 ))
    local prb_idx=$(( lbl_idx + 1 ))
    local lbl="${tokens[${lbl_idx}]}"
    local prb="${tokens[${prb_idx}]}"
    if [[ "${r}" -gt 1 ]]; then
      echo ""
    fi
    print_label_details "${lbl}" "${prb}" "${r}"
    r=$(( r + 1 ))
  done

  # Show compact top-3 probability bar at bottom
  if [[ "${total_pairs}" -ge 2 ]]; then
    local scores_str=""
    local s=1
    local max_s=3
    if [[ "${total_pairs}" -lt 3 ]]; then
      max_s="${total_pairs}"
    fi
    while [[ "${s}" -le "${max_s}" ]]; do
      local li=$(( (s - 1) * 2 ))
      local pi=$(( li + 1 ))
      local slbl="${tokens[${li}]#__label__}"
      local spct
      spct="$(awk -v p="${tokens[${pi}]}" 'BEGIN { printf "%.1f%%", p * 100 }')"
      if [[ -n "${scores_str}" ]]; then
        scores_str="${scores_str}  |  "
      fi
      scores_str="${scores_str}${slbl}=${spct}"
      s=$(( s + 1 ))
    done
    echo "  Top-3    : ${scores_str}"
  fi
}

case "${MODE}" in
  query)
    if [[ -z "${QUERY_TEXT}" ]]; then
      echo "[ERROR] Empty query string." >&2
      exit 1
    fi
    diagnose_one "${QUERY_TEXT}"
    ;;

  file)
    if [[ ! -f "${INPUT_FILE}" ]]; then
      echo "[ERROR] Input file not found: ${INPUT_FILE}" >&2
      exit 1
    fi
    COUNT=0
    while IFS= read -r line || [[ -n "${line}" ]]; do
      trimmed="$(printf '%s' "${line}" | sed -E 's/^ +//; s/ +$//')"
      [[ -z "${trimmed}" || "${trimmed}" == \#* ]] && continue
      COUNT=$(( COUNT + 1 ))
      diagnose_one "${trimmed}"
    done < "${INPUT_FILE}"
    if [[ "${JSON_OUT}" -eq 0 ]]; then
      echo "================================================================================"
      echo "  Processed ${COUNT} sample inputs from ${INPUT_FILE}"
      echo "================================================================================"
    fi
    ;;

  stdin)
    while IFS= read -r line || [[ -n "${line}" ]]; do
      trimmed="$(printf '%s' "${line}" | sed -E 's/^ +//; s/ +$//')"
      [[ -z "${trimmed}" || "${trimmed}" == \#* ]] && continue
      diagnose_one "${trimmed}"
    done
    ;;

  interactive)
    echo "================================================================================"
    echo "  Interactive K8s / Helm / Azure AKS Debugger (gofasttext)"
    echo "================================================================================"
    echo "Paste an error log, kubectl event, helm error, az aks message, or symptom."
    echo "Commands: 'list [kubectl|helm|az-aks]', 'quit' / 'exit' (or Ctrl+D)."
    echo ""
    while true; do
      printf "k8s-debug> "
      if ! IFS= read -r line; then
        echo ""
        break
      fi
      trimmed="$(printf '%s' "${line}" | sed -E 's/^ +//; s/ +$//')"
      [[ -z "${trimmed}" ]] && continue
      case "${trimmed}" in
        quit|exit) break ;;
        list)
          list_catalog "all"
          ;;
        list\ *)
          list_catalog "${trimmed#list }"
          ;;
        help|\?)
          echo "  Type any K8s/Helm/AKS issue description, 'list [kubectl|helm|az-aks]', or 'quit'."
          ;;
        *)
          diagnose_one "${trimmed}"
          ;;
      esac
      echo ""
    done
    ;;
esac
