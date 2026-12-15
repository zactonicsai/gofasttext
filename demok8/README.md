# K8s, Helm, & Azure CLI AKS Troubleshooting Assistant (`gofasttext`)

A pure-Go **fastText** supervised classifier and shell-script troubleshooting CLI (`./k8s-debug.sh`) for diagnosing **Kubernetes (`kubectl`)**, **Helm (`helm`)**, and **Azure Kubernetes Service (`az aks`)** issues. Paste any error message, `kubectl` event, container log, `helm` failure, `az aks` error, or plain-English symptom to receive:

1. **Issue Classification & Confidence Score** (across **24 operational categories**: 9 `kubectl`, 6 `helm`, 9 `az aks`)
2. **Identify Command** (`kubectl`, `helm`, or `az` CLI command to pinpoint root cause)
3. **Log Command** (`kubectl`, `helm`, or `az` CLI command to capture diagnostic logs/events)
4. **Fix Hint** (next remediation step)

---

## Project Layout

```text
.
├── Makefile                              # Convenience targets: build, train, verify, demo, list
├── k8s-debug.sh                          # Main shell CLI that queries gofasttext & maps to commands
├── data/
│   ├── issue_catalog.tsv                 # 24-class catalog with identify & log commands
│   ├── k8s_helm_aks.train                # 720 stratified training examples (30/class)
│   ├── k8s_helm_aks.valid                # 144 unseen validation examples (6/class)
│   └── k8s_helm_aks.test                 # 144 unseen held-out test examples (6/class)
├── docs/
│   └── COMMON_K8S_HELM_AKS_ISSUES.md     # Complete reference guide of all 24 issues & CLI commands
├── models/
│   ├── k8s_helm_aks.bin                  # Trained fastText binary model (v12 format)
│   ├── k8s_helm_aks.ftz                  # Quantized compact model (~683 KB)
│   └── k8s_helm_aks.vec                  # Exported word embeddings
├── samples/
│   ├── sample_inputs.txt                 # 15 mixed kubectl, helm, and az aks sample queries
│   ├── sample_kubectl_events.log         # Sample Kubernetes pod/storage/DNS/RBAC events
│   ├── sample_helm_errors.log            # Sample Helm release/template/repo/hook/webhook errors
│   ├── sample_aks_errors.log             # Sample Azure AKS ACR/auth/quota/CNI/CSI/WI/LB/upgrade errors
│   └── verification_cases.tsv            # 26 unseen end-to-end CLI verification cases (incl. typos)
├── scripts/
│   ├── build.sh                          # Runs Go unit tests & compiles gofasttext/fasttext
│   ├── generate_dataset.py               # Reproducibly generates stratified .train/.valid/.test splits
│   ├── train.sh                          # Trains (and optionally autotunes/quantizes) the model
│   ├── verify_model.sh                   # Evaluates P@1, R@1, per-label F1, and 26 CLI assertions
│   └── k8s_debug_cli.sh                  # Wrapper invoking ../k8s-debug.sh
└── gofasttext/                           # Pure-Go fastText implementation (zero external dependencies)
    ├── cmd/fasttext/main.go              # CLI entrypoint (supervised, quantize, test, predict-prob, ...)
    └── pkg/ft/                           # Core dictionary, subwords, matrices, PQ, losses, autotune
```

---

## Step-by-Step: Build, Train, Test, & Verify

### 1. Build & Test the Go `fasttext` Engine
Runs `go test -v ./...` inside `gofasttext/` and compiles `gofasttext/fasttext`:

```bash
./scripts/build.sh
# or: make build
```

### 2. Train (and Optionally Quantize or Autotune) the Model
Trains the 24-class supervised model on `data/k8s_helm_aks.train` and saves `models/k8s_helm_aks.bin` (and `.ftz` when `--quantize` is passed):

```bash
# Standard deterministic training
./scripts/train.sh

# Train + build compact quantized model (models/k8s_helm_aks.ftz, ~683 KB)
./scripts/train.sh --quantize

# Hyperparameter autotuning against data/k8s_helm_aks.valid
./scripts/train.sh --autotune 15
```

*(Optional)* Regenerate the stratified `.train` / `.valid` / `.test` files from source patterns:
```bash
python3 ./scripts/generate_dataset.py
```

### 3. Test & Verify the Model
Evaluates held-out accuracy (`fasttext test` and `fasttext test-label` on `data/k8s_helm_aks.test`) and runs 26 end-to-end CLI verification assertions (`samples/verification_cases.tsv`):

```bash
# Verify full .bin model
./scripts/verify_model.sh

# Verify quantized .ftz model
./scripts/verify_model.sh --model models/k8s_helm_aks.ftz
```

**Verified Benchmark Results:**
- **Held-out Test Top-1 (`P@1` / `R@1`):** `0.979` (`97.9%` across 144 unseen test examples, 24 classes)
- **Held-out Test Top-3 Recall (`R@3`):** `1.000` (`100%`)
- **End-to-End CLI Verification Suite:** `26/26` (`100%`, including typo resilience)

---

## Using the `k8s-debug.sh` Shell CLI

### Single Query (`kubectl`, `helm`, or `az aks`)

```bash
# Kubernetes (kubectl) example
./k8s-debug.sh "Last State: Terminated Reason: OOMKilled Exit Code: 137"

# Helm example
./k8s-debug.sh "Error: UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress"

# Azure CLI AKS (az aks) example
./k8s-debug.sh "Failed to pull image mycorp.azurecr.io/api:v2 401 Unauthorized"

# Show top-2 candidate diagnoses
./k8s-debug.sh --top 2 "AKS LoadBalancer service EXTERNAL-IP stuck on pending"

# Emit machine-readable JSON
./k8s-debug.sh --json "AADSTS70021 No matching federated identity record found on AKS pod"
```

### Batch Triage Sample Input Files or Piped Logs

```bash
# Run mixed sample inputs (kubectl + helm + az aks)
./k8s-debug.sh --file samples/sample_inputs.txt

# Run tool-specific sample logs
./k8s-debug.sh --file samples/sample_kubectl_events.log
./k8s-debug.sh --file samples/sample_helm_errors.log
./k8s-debug.sh --file samples/sample_aks_errors.log

# Pipe lines via stdin (e.g., from live kubectl events or log files)
cat samples/sample_aks_errors.log | ./k8s-debug.sh --stdin
```

### List All Common Issues & Diagnostic Commands

```bash
./k8s-debug.sh --list all       # All 24 issue categories
./k8s-debug.sh --list kubectl   # 9 Kubernetes core categories
./k8s-debug.sh --list helm      # 6 Helm release/chart categories
./k8s-debug.sh --list az-aks    # 9 Azure CLI AKS categories

# Inspect a single category by label
./k8s-debug.sh --show aks_workload_identity_keyvault
```

### Interactive Troubleshooting Mode

```bash
./k8s-debug.sh --interactive
```

---

## Direct `gofasttext` CLI Commands

You can also invoke `./gofasttext/fasttext` directly:

```bash
# Evaluate top-1 and per-label F1 on held-out test set
./gofasttext/fasttext test models/k8s_helm_aks.bin data/k8s_helm_aks.test
./gofasttext/fasttext test-label models/k8s_helm_aks.bin data/k8s_helm_aks.test

# Raw probability prediction from stdin
echo "az aks upgrade failed Cannot evict pod violate disruption budget" | \
  ./gofasttext/fasttext predict-prob models/k8s_helm_aks.bin - 3
```

See [docs/COMMON_K8S_HELM_AKS_ISSUES.md](docs/COMMON_K8S_HELM_AKS_ISSUES.md) for the complete 24-issue troubleshooting table.
