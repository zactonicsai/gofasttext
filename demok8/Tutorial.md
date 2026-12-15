# K8s, Helm, & Azure CLI AKS Troubleshooting Tutorial (`gofasttext`)

A hands-on tutorial and reference CLI showing how to use **pure-Go fastText (`gofasttext`)** + a **deterministic command catalog** (`./k8s-debug.sh`) to debug **Kubernetes (`kubectl`)**, **Helm (`helm`)**, and **Azure Kubernetes Service (`az aks`)** issues—and how this architecture compares to Large Language Models (LLMs) like ChatGPT for step-by-step operational procedures.

---

## Table of Contents

1. [What This Project Does & Architecture](#1-what-this-project-does--architecture)
2. [Hands-On Tutorial: Build, Train, Test, Verify, & Run](#2-hands-on-tutorial-build-train-test-verify--run)
   - [Step 1: Build & Unit-Test `gofasttext`](#step-1-build--unit-test-gofasttext)
   - [Step 2: Understand the Training Data & Catalog Format](#step-2-understand-the-training-data--catalog-format)
   - [Step 3: Train, Autotune, & Quantize the Model](#step-3-train-autotune--quantize-the-model)
   - [Step 4: Test & Verify Model Accuracy](#step-4-test--verify-model-accuracy)
   - [Step 5: Run the `k8s-debug.sh` Shell CLI](#step-5-run-the-k8s-debugsh-shell-cli)
   - [Step 6: Extend the System with a New Procedure](#step-6-extend-the-system-with-a-new-procedure)
3. [How This Differs from LLMs Like ChatGPT](#3-how-this-differs-from-llms-like-chatgpt)
4. [Procedural Accuracy: When Is fastText + Runbooks More Accurate Than an LLM—and When Is It Not?](#4-procedural-accuracy-when-is-fasttext--runbooks-more-accurate-than-an-llmand-when-is-it-not)
5. [Pros and Cons Breakdown](#5-pros-and-cons-breakdown)
6. [Best Practices (and the Hybrid fastText + LLM Pattern)](#6-best-practices-and-the-hybrid-fasttext--llm-pattern)
7. [Project File Reference](#7-project-file-reference)

---

## 1. What This Project Does & Architecture

When an engineer or CI pipeline encounters a broken pod, a stuck Helm release, or an Azure AKS provisioning failure, `./k8s-debug.sh` takes the raw error log or plain-English symptom and executes a **two-stage deterministic pipeline**:

```mermaid
flowchart LR
    A["Raw Error Log or Symptom (kubectl, helm, az aks)"] --> B["Stage 1: gofasttext Classifier (683 KB .ftz, under 1 ms)"]
    B --> C["Predicted Label + Confidence (e.g. aks_acr_pull_unauthorized 99.7%)"]
    C --> D["Stage 2: Vetted Catalog Lookup (data/issue_catalog.tsv)"]
    D --> E["Exact SOP: 1. Identify Cmd  2. Log Cmd  3. Fix Hint"]
```

Crucially, **the ML model never generates shell commands token-by-token**. Instead:
- **Stage 1 (`gofasttext`)** classifies noisy, varied input text (including typos and unseen pod/cluster names) into one of **24 known operational issue categories** (`9 kubectl`, `6 helm`, `9 az aks`) with a calibrated softmax probability.
- **Stage 2 (`data/issue_catalog.tsv`)** retrieves **100% human-authored, peer-reviewed `kubectl`, `helm`, and `az` CLI commands** to **identify** the issue and **capture diagnostic logs**.

---

## 2. Hands-On Tutorial: Build, Train, Test, Verify, & Run

### Step 1: Build & Unit-Test `gofasttext`

The repository includes a pure-Go implementation of fastText (`gofasttext/`) with zero external dependencies and full binary compatibility (`.bin` / `.ftz`, magic `793712314`, version `12`) with C++ fastText.

Run the build script to execute Go unit tests (`go test -v ./...`) and compile `gofasttext/fasttext`:

```bash
./scripts/build.sh
# Or via Make:
make build
```

Verify the compiled binary directly:

```bash
./gofasttext/fasttext --help
```

---

### Step 2: Understand the Training Data & Catalog Format

FastText supervised training uses one plain-text example per line, starting with a `__label__<category>` token followed by example text:

```text
__label__k8s_oom_killed Last State Terminated Reason OOMKilled Exit Code 137 container exceeded memory limit
__label__helm_operation_in_progress Error UPGRADE FAILED another operation (install/upgrade/rollback) is in progress
__label__aks_acr_pull_unauthorized Failed to pull image mycorpprod.azurecr.io/payments/api:v1.4.2 401 Unauthorized
```

Our dataset (`1,008` total examples across `24` classes, zero overlap across splits) is stored in `data/`:
- `data/k8s_helm_aks.train` — **720 training examples** (`30` per class)
- `data/k8s_helm_aks.valid` — **144 validation examples** (`6` per class, used for hyperparameter tuning)
- `data/k8s_helm_aks.test` — **144 held-out test examples** (`6` per class, never seen during training)

Each `__label__*` maps directly to a row in `data/issue_catalog.tsv` containing 7 tab-separated columns:
`label`, `tool` (`kubectl` | `helm` | `az-aks`), `title`, `summary`, `identify_cmd`, `log_cmd`, and `fix_hint`.

---

### Step 3: Train, Autotune, & Quantize the Model

Run `./scripts/train.sh` to train the supervised classifier:

```bash
# Train full model + create compressed 683 KB quantized model (.ftz)
./scripts/train.sh --quantize
```

Key fastText hyperparameters used by `scripts/train.sh` (and why they matter for Kubernetes/AKS logs):
- `-wordNgrams 2`: Captures two-word phrases where word order changes meaning (e.g., `pending-upgrade`, `no endpoints`, `exit 137`, `not found`).
- `-minn 3 -maxn 5`: Breaks every word into 3-to-5 character subwords (e.g., `<azur`, `zurec`, `recri`, `azurecr.io>`), allowing the model to recognize **unseen registry names, pod hashes, and typos** like `crashloopbackof` or `upgarde`.
- `-dim 64 -epoch 40 -lr 0.6 -loss softmax`: Learns 64-dimensional embeddings and outputs normalized probabilities across all 24 classes in **~0.15 seconds**.
- `quantize` (`--quantize`): Compresses `models/k8s_helm_aks.bin` (`25 MB`) down to `models/k8s_helm_aks.ftz` (**`683 KB`—37x smaller**) with identical `97.9%` test accuracy.

You can also let `gofasttext` automatically search hyperparameters against the validation set:

```bash
./scripts/train.sh --autotune 15
```

---

### Step 4: Test & Verify Model Accuracy

Never trust a classifier without evaluating it on held-out data. Run `./scripts/verify_model.sh`:

```bash
# Verify standard .bin model
./scripts/verify_model.sh

# Verify quantized 683 KB .ftz model
./scripts/verify_model.sh --model models/k8s_helm_aks.ftz
```

What `verify_model.sh` checks:
1. **`fasttext dump`**: Confirms binary header & model hyperparameters.
2. **`fasttext test` (Top-1 & Top-3)**: Measures overall Precision (`P@1 = 0.979`) and Recall (`R@1 = 0.979`, `R@3 = 1.000`) across all 144 unseen test examples.
3. **`fasttext test-label`**: Prints per-class `F1-Score`, `Precision`, and `Recall` for each of the 24 `kubectl`, `helm`, and `az aks` categories so weak classes cannot hide behind averages.
4. **End-to-End CLI Gate (`samples/verification_cases.tsv`)**: Runs 26 unseen queries (including typos) through `./k8s-debug.sh --json` and verifies `26/26` return the expected label, tool domain, identify command, and log command.

---

### Step 5: Run the `k8s-debug.sh` Shell CLI

#### A. Classify a Single Error or Symptom

```bash
./k8s-debug.sh "Last State: Terminated Reason: OOMKilled Exit Code: 137"
./k8s-debug.sh "UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress"
./k8s-debug.sh "AADSTS70021 No matching federated identity record found on AKS pod"
```

Example output:
```text
--------------------------------------------------------------------------------
  Query    : Failed to pull image mycorp.azurecr.io/api:v2 401 Unauthorized
--------------------------------------------------------------------------------
  Match #1 : AKS Cannot Pull Image from Azure Container Registry (401 Unauthorized / AcrPull)  [az-aks | confidence: 99.6%]
  Category : aks_acr_pull_unauthorized
  Summary  : AKS nodes fail to pull images from '*.azurecr.io' with '401 Unauthorized' or 'authentication required' because the cluster kubelet managed identity lacks AcrPull RBAC on the ACR or ACR firewall blocks node egress.
  Identify : az aks check-acr --resource-group <rg> --name <aks-cluster> --acr <acr-name>.azurecr.io
  Log Cmd  : az acr repository show-tags --name <acr-name> --repository <repo> -o table && kubectl describe pod <pod> -n <ns>
  Fix Hint : Attach ACR to AKS ('az aks update -g <rg> -n <aks-cluster> --attach-acr <acr-name>') to grant kubelet identity AcrPull, and check ACR private endpoint / network rules.
  Top-3    : aks_acr_pull_unauthorized=99.6%  |  k8s_image_pull_error=0.2%  |  aks_auth_kubelogin_kubeconfig=0.1%
```

#### B. Show Top-K Candidates or JSON Output

```bash
# View top 2 possible playbooks when an error spans multiple layers
./k8s-debug.sh --top 2 "Service EXTERNAL-IP stuck on pending in AKS"

# Emit structured JSON for CI pipelines or scripts
./k8s-debug.sh --json "Warning FailedMount Unable to attach or mount volumes timed out"
```

#### C. Batch-Process Sample Input Files or Live Piped Logs

```bash
# Mixed kubectl + helm + az aks sample suite (15 cases)
./k8s-debug.sh --file samples/sample_inputs.txt

# Tool-specific log files
./k8s-debug.sh --file samples/sample_kubectl_events.log
./k8s-debug.sh --file samples/sample_helm_errors.log
./k8s-debug.sh --file samples/sample_aks_errors.log

# Pipe from stdin
cat samples/sample_aks_errors.log | ./k8s-debug.sh --stdin
```

#### D. Browse the Catalog or Launch Interactive Mode

```bash
./k8s-debug.sh --list all        # List all 24 issues & commands (or: kubectl, helm, az-aks)
./k8s-debug.sh --show k8s_probe_failed
./k8s-debug.sh --interactive     # Interactive troubleshooting REPL
```

---

### Step 6: Extend the System with a New Procedure

Adding a 25th organizational SOP takes under two minutes:
1. **Add one row** to `data/issue_catalog.tsv` with your new `__label__<name>`, tool, summary, vetted `identify_cmd`, `log_cmd`, and `fix_hint`.
2. **Add 20–30 varied example lines** to `data/k8s_helm_aks.train` (and 5–6 unseen lines each to `.valid` and `.test`, or add the class to `scripts/generate_dataset.py` and run `python3 scripts/generate_dataset.py`).
3. **Retrain & verify** in `< 1 second`:
   ```bash
   ./scripts/train.sh --quantize && ./scripts/verify_model.sh
   ```

---

## 3. How This Differs from LLMs Like ChatGPT

Although both `gofasttext` and LLMs (ChatGPT, Claude, Gemini, Llama) process natural language and error logs, they operate on **fundamentally different mathematical and operational paradigms**:

| Dimension | `gofasttext` + Runbook Catalog (This Repo) | Large Language Models (e.g., ChatGPT) |
| --- | --- | --- |
| **Core Mechanism** | **Discriminative Classifier + Deterministic Lookup:** Averages word, bigram, and character-subword vectors (`dim=64`) to score a closed set of labels, then retrieves an exact pre-approved runbook row. | **Autoregressive Token Generator:** Deep Transformer (billions of parameters) predicting output text one token at a time (`P(token_t \| context)`). |
| **Command Generation** | **Zero generation:** Commands are immutable, human-tested strings stored in git (`issue_catalog.tsv`). | **Probabilistic synthesis:** Every CLI flag, resource type, and step is synthesized dynamically unless grounded by strict external retrieval. |
| **Determinism** | **100% deterministic:** Identical input always returns the exact same label, score, and procedure. | **Non-deterministic:** Output phrasing, step order, and flags can vary across runs, temperatures, or silent model updates. |
| **Speed & Latency** | **`< 1 ms` per query** (`~680,000 words/sec` on a single CPU core); can triage 10,000 log lines per second. | **`1–15+ seconds` per query** over network/GPU; impractical to run synchronously on every log line at scale. |
| **Size & Offline Operation** | **`683 KB` `.ftz` model + `2.9 MB` Go binary**; runs 100% offline inside air-gapped jumpboxes, CI containers, or during total internet/DNS outages. | Requires cloud API connectivity (which may be unreachable during an outage!) or multi-GB local GPU/VRAM hardware. |
| **Security & Data Privacy** | **Zero data egress:** Sensitive cluster FQDNs, internal IPs, namespaces, and error dumps never leave your machine. | Sending raw production logs to external APIs risks leaking internal hostnames, tenant IDs, or secrets unless scrubbed/enterprise-hosted. |
| **Training & Operating Cost** | **`\$0`**, trains from scratch in **`0.15 seconds`** on any laptop CPU. | Per-token API cost or dedicated GPU infrastructure cost. |
| **Open-World Reasoning** | **Closed-world:** Only knows the categories in your training set (`24` classes here). | **Open-world:** Can reason across novel, multi-layered, or previously unseen technologies and error combinations. |

---

## 4. Procedural Accuracy: When Is fastText + Runbooks More Accurate Than an LLM—and When Is It Not?

A common misconception is that *"bigger model = more accurate procedures."* In production infrastructure operations, **accuracy means two separate things**:
1. **Intent/Symptom Recognition** (*Did we identify the right problem?*)
2. **Procedural & Syntactic Fidelity** (*Are the exact step-by-step commands safe, compliant, and syntactically valid for our stack?*)

### Why fastText + Vetted Catalog CAN Be More Accurate Than an LLM for Step-by-Step Procedures

1. **Zero Hallucinated CLI Flags or Deprecated Syntax**
   - `kubectl`, `helm`, and `az aks` evolve rapidly. General-purpose LLMs frequently blend versions—suggesting removed Helm v2 flags (`--tiller-namespace`), deprecated `kubectl run --generator=...` flags, or plausible-sounding `az aks` flags that do not exist.
   - Because `./k8s-debug.sh` separates *classification* (`gofasttext`) from *procedure storage* (`issue_catalog.tsv`), **it is mathematically impossible for the tool to invent a fake CLI flag**. If the classification is right (`97.9%` `P@1`), the procedure is **100% syntactically valid**.

2. **Strict Step Ordering & Incident-Response Discipline (SOP Compliance)**
   - During a production outage, **step order matters**. For example:
     - On a `CrashLoopBackOff` or `OOMKilled` pod, an operator must capture `kubectl logs <pod> --previous` and pod events **before** restarting or deleting the pod (which destroys the evidence).
     - On a stuck Helm release (`another operation is in progress`), an operator must inspect `helm history` and `helm status` **before** rolling back or touching `sh.helm.release.v1.*` secrets.
     - On an `az aks upgrade` failure, checking `kubectl get pdb -A` must happen **before** cordoning/draining nodes manually.
   - An LLM asked *"how do I fix X?"* often jumps straight to destructive remediation (`kubectl delete`, `--force --grace-period=0`) or varies the steps depending on prompt wording. A cataloged runbook enforces **Identify -> Capture Logs -> Fix Hint** in the exact order approved by your SRE team every single time.

3. **Environment-Specific Ground Truth**
   - Generic LLMs do not know your organization's naming conventions, AKS managed resource group patterns (`MC_<rg>_<cluster>_<region>`), internal Helm conventions, or preferred debug images (`mcr.microsoft.com/cbl-mariner/busybox:2.0`). A fastText runbook encodes *your* team's exact verified procedures.

4. **Deterministic Regression Testing & Calibrated Confidence**
   - With `./scripts/verify_model.sh`, every pull request can prove `P@1 >= 0.95` across a locked test suite in `0.2s`. Furthermore, `gofasttext` outputs an explicit probability (e.g., `99.6%` vs `41.2%`), making it trivial for automation to say *"Confidence is only 41%—show top 3 playbooks or escalate"* instead of guessing confidently.

---

### When fastText + Runbooks Is NOT More Accurate Than an LLM (Where LLMs Win)

Being honest about boundaries is essential—**fastText is not a silver bullet**, and there are clear scenarios where an LLM is far superior:

1. **Novel / Unseen Failure Modes (The Closed-World Limit)**
   - If your cluster hits an issue outside the 24 trained classes (for instance, a Linux kernel eBPF regression in Cilium or a custom operator panic), `gofasttext` **cannot invent a 25th answer**—it will map the text to whichever of the 24 classes shares the most n-grams/subwords. An LLM can read an unfamiliar stack trace and reason from first principles.

2. **Multi-Hop / Compound Outages**
   - Real-world incidents sometimes combine multiple problems in one paste (e.g., *"az aks upgrade failed because maxSurge hit SubnetIsFull, which caused our Helm `--atomic` deploy to roll back"*). Because fastText averages word/subword embeddings across the input, a compound prompt splits probability mass across classes (which `--top 3` helps surface), whereas an LLM can explain *how Cause A triggered Symptom B and Symptom C*.

3. **Context-Specific Variable Extraction & Script Customization**
   - `./k8s-debug.sh` outputs clean templates with placeholders (`kubectl logs <pod> -n <ns> --previous`). If you paste a 150-line `kubectl describe pod payments-api-7d9f8b-xk2lm -n prod-us` output into ChatGPT, the LLM can extract `payments-api-7d9f8b-xk2lm` and `prod-us` directly into ready-to-copy commands and interpret specific values inside the YAML (such as noticing `initialDelaySeconds: 1` is too low for a Java service).

4. **Deep Syntactic Negation & Conversational Follow-Ups**
   - If a user writes *"It is NOT an ACR 401 unauthorized issue and NOT kubelogin—we already checked ACR pull and tokens work, the pod just can't reach CoreDNS"*, the presence of words like `ACR`, `401`, and `kubelogin` still contributes vector weight in a bag-of-n-grams model, whereas an LLM understands natural-language negation and multi-turn dialogue (`"That command returned empty endpoints—what next?"`).

---

## 5. Pros and Cons Breakdown

### Pros of `gofasttext` + Runbook CLI
- **Zero hallucination risk:** Every command comes verbatim from version-controlled, peer-reviewed runbooks.
- **Blazing fast & tiny:** `< 1 ms` inference, `0.15s` training, `683 KB` quantized model, zero GPU or external dependencies.
- **Works when everything else is broken:** Runs completely offline on an air-gapped jumpbox even when cluster DNS, egress NAT, or cloud APIs are down.
- **Private by design:** Zero production logs, secrets, or tenant metadata leave your workstation or CI runner.
- **Typo & identifier resilient:** Character subwords (`-minn 3 -maxn 5`) gracefully handle typos (`crashloopbackof`, `upgarde`) and arbitrary pod hashes.
- **CI-verifiable:** Deterministic `P@1`, `R@1`, and per-label `F1` metrics prevent silent quality regressions.

### Cons of `gofasttext` + Runbook CLI
- **Closed taxonomy:** Cannot diagnose failure categories that have not been added to `issue_catalog.tsv` and `.train`.
- **Static placeholders:** Emits `<pod>`, `<ns>`, `<rg>` placeholders unless paired with a shell/regex parser or downstream LLM.
- **Shallow compositional syntax:** Averages n-gram embeddings rather than performing deep logical/causal reasoning over multi-page dumps.
- **Upfront curation required:** Requires curating ~20–30 representative training examples whenever you introduce a new operational category.

---

## 6. Best Practices (and the Hybrid fastText + LLM Pattern)

### A. Best Practices for fastText Operational Classifiers
1. **One Label = One Actionable Procedure:** Design labels around *distinct diagnostic workflows* (`aks_acr_pull_unauthorized` vs. generic `k8s_image_pull_error`) because the remediation commands (`az aks check-acr` vs. `imagePullSecrets`) differ. If two labels share the exact same commands, merge them; if one label requires two completely different toolchains, split it.
2. **Train on Both Machine Logs AND Human Questions:** Engineers paste raw events (`Warning FailedScheduling 0/6 nodes...`) *and* type casual descriptions (`my pod is stuck pending not enough cpu`). Include both styles in `.train` so the CLI works equally well for automated log pipes and human operators.
3. **Always Enable Word Bigrams + Character Subwords:** For CLI/log domains, `-wordNgrams 2 -minn 3 -maxn 5` consistently outperforms plain bag-of-words by capturing multi-word error codes and handling noisy domain tokens (`azurecr.io`, `AADSTS70021`, `BackoffLimitExceeded`).
4. **Enforce Confidence Thresholds in Automation:**
   - **High confidence (`>= 0.75`):** Display the primary matched procedure directly.
   - **Medium confidence (`0.40 – 0.74`):** Run with `--top 3` so the operator sees runner-up possibilities on ambiguous or multi-layer symptoms.
   - **Low confidence (`< 0.40`):** Treat as out-of-distribution / unknown rather than forcing a bad match.
5. **Structure Every Runbook as Identify -> Log -> Fix:** Always capture ephemeral diagnostic state (`--previous` logs, Kubernetes events, Helm revision history, Azure Activity Logs) *before* executing state-changing fixes.
6. **Close the Incident Loop via Git:** After every novel production post-mortem, add the real anonymized error line to `.train` / `.test` and run `./scripts/verify_model.sh` in CI.

### B. The Gold-Standard Hybrid Architecture: `gofasttext` Router + LLM

You do not have to choose exclusively between fastText and an LLM—in modern SRE tooling, **combining them gives you the accuracy, speed, and safety of both**:

```mermaid
flowchart TD
    L["Live Logs / CI / Engineer Query"] --> FT["Layer 1: gofasttext (Local, under 1 ms, zero API cost)"]
    FT -->|"Confidence >= 0.75 (known recurring issue)"| RB["Return Vetted SOP Commands Instantly (issue_catalog.tsv)"]
    FT -->|"Optional Grounded Context"| LLM1["Optional LLM Formatter: Fills pod, ns, rg into locked SOP"]
    FT -->|"Confidence < 0.45 (novel or multi-cause edge case)"| LLM2["Layer 2: Escalate to Reasoning LLM + Flag for New Runbook"]
```

Why this **Hybrid Router + Grounded Playbook** pattern works best:
- **90%+ of recurring operational issues** (`CrashLoopBackOff`, `OOMKilled`, `pending-upgrade` Helm locks, `AcrPull` 401s, `SubnetIsFull`, `AADSTS70021`, PDB upgrade blocks) are answered locally in **`< 1 ms` at `\$0` cost with zero hallucinated flags**.
- When an LLM *is* invoked, feeding it the JSON output of `./k8s-debug.sh --json "<error>"` **grounds the LLM in your organization's exact approved commands**, constraining the LLM to parameter substitution and explanation rather than inventing risky procedures from scratch.

---

## 7. Project File Reference

| File / Directory | Purpose |
| --- | --- |
| [k8s-debug.sh](./k8s-debug.sh) | Main shell CLI (`--query`, `--file`, `--stdin`, `--interactive`, `--list`, `--show`, `--top`, `--json`) |
| [Makefile](./Makefile) | Shortcut targets: `make build`, `make train`, `make train-quantize`, `make verify`, `make demo`, `make list` |
| [data/issue_catalog.tsv](./data/issue_catalog.tsv) | 24-class diagnostic playbook mapping labels to `kubectl`, `helm`, and `az` identify & log commands |
| [data/k8s_helm_aks.train](./data/k8s_helm_aks.train) | 720 stratified training examples (`30/class`) |
| [data/k8s_helm_aks.valid](./data/k8s_helm_aks.valid) | 144 stratified validation examples (`6/class`) |
| [data/k8s_helm_aks.test](./data/k8s_helm_aks.test) | 144 stratified held-out test examples (`6/class`) |
| [docs/COMMON_K8S_HELM_AKS_ISSUES.md](./docs/COMMON_K8S_HELM_AKS_ISSUES.md) | Full human-readable reference of all 24 Kubernetes, Helm, and Azure AKS issues & commands |
| [scripts/build.sh](./scripts/build.sh) | Runs Go unit tests and compiles `gofasttext/fasttext` |
| [scripts/generate_dataset.py](./scripts/generate_dataset.py) | Deterministic generator for leak-free `.train` / `.valid` / `.test` splits |
| [scripts/train.sh](./scripts/train.sh) | Trains supervised classifier (`--autotune`, `--quantize`) |
| [scripts/verify_model.sh](./scripts/verify_model.sh) | Evaluates `P@1`, `R@1`, per-class `F1`, and 26 end-to-end CLI verification cases |
| [samples/sample_inputs.txt](./samples/sample_inputs.txt) | 15 mixed `kubectl`, `helm`, and `az aks` sample inputs (+ tool-specific `.log` files in `samples/`) |
| [gofasttext/](./gofasttext) | Pure-Go fastText library (`pkg/ft`) and CLI (`cmd/fasttext`) |
