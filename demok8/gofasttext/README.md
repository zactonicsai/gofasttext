# fastText (Go)

A pure-Go implementation of [fastText](https://fasttext.cc/) for efficient learning of word representations (`skipgram`, `cbow`) and sentence classification (`supervised`), featuring CLI parity and binary model compatibility (`.bin` / `.ftz`) with C++ fastText.

## Features

- **Supervised text classification** (`supervised`) with `softmax`, `hs` (hierarchical softmax), `ns` (negative sampling), and `one-vs-all` (`ova`) losses, word n-grams (`-wordNgrams`), and character subwords (`-minn`/`-maxn`).
- **Word representations** (`skipgram`, `cbow`) with subword embeddings, nearest neighbors (`nn`), analogies (`analogies`), and vector export (`print-word-vectors`, `print-sentence-vectors`, `print-ngrams`).
- **Evaluation & inference** (`test`, `test-label`, `predict`, `predict-prob`, `dump`).
- **Product quantization** (`quantize`) with `-cutoff`, `-retrain`, `-qnorm`, `-qout`, `-dsub`.
- **Hyperparameter optimization** (`-autotune-validation`, `-autotune-metric`, `-autotune-predictions`, `-autotune-duration`, `-autotune-modelsize`).
- **Binary format compatible** with C++ fastText (magic `793712314`, version `12`).
- **Zero external dependencies** — pure Go standard library.

## Build

```bash
cd go
make build
# or: go build -o fasttext ./cmd/fasttext
```

Check supervised CLI help:

```bash
./fasttext supervised
```

## Example Datasets: Kubernetes Errors & `kubectl` Log Responses

Two ready-to-use multi-class datasets are included under `examples/`:

1. **Kubernetes Errors** (`examples/k8s_errors.{train,valid,test}`):
   Classifies cluster/pod/node error messages into 10 labels:
   `__label__CrashLoopBackOff`, `__label__ImagePullBackOff`, `__label__OOMKilled`, `__label__CreateContainerConfigError`, `__label__SchedulingFailed`, `__label__ProbeFailed`, `__label__VolumeMountError`, `__label__NetworkError`, `__label__RBACForbidden`, `__label__Evicted`.

2. **`kubectl` Log Responses** (`examples/kubectl_logs.{train,valid,test}`):
   Classifies `kubectl` CLI responses and container log lines into 10 operational categories:
   `__label__healthy_startup`, `__label__db_connection_error`, `__label__auth_error`, `__label__rate_limit_throttle`, `__label__timeout_upstream`, `__label__crash_panic`, `__label__config_missing`, `__label__kubectl_cli_error`, `__label__storage_io_error`, `__label__dns_resolution_error`.

3. **Fruit Freshness & Rot Detection** (`examples/fruit_rot.{train,valid,test}`):
   Robust 3-class dataset (300 train / 60 valid / 60 test examples across 25+ fruits, sensory cues, and edge cases like natural grape bloom, pear russeting, dark avocado skin, and banana sugar spots) classifying user-described characteristics into:
   `__label__fresh`, `__label__overripe`, `__label__rotten`.
   - Train (with step-by-step info): `./examples/train_fruit_rot.sh` (supports `--autotune [seconds]` and `--quantize`)
   - Test & run curated examples: `./examples/test_fruit_rot.sh` (supports `--query "<text>"`, `--interactive`, `--model <path>`, `--train`)

### Quick Start

```bash
# Train a supervised Kubernetes error classifier
./fasttext supervised \
  -input examples/k8s_errors.train \
  -output result/k8s_errors \
  -epoch 25 -lr 0.5 -wordNgrams 2 -bucket 50000 -dim 50 -thread 4

# Evaluate on held-out test set
./fasttext test result/k8s_errors.bin examples/k8s_errors.test
./fasttext test-label result/k8s_errors.bin examples/k8s_errors.test

# Predict interactively from stdin
echo "Warning FailedMount MountVolume.SetUp failed for volume pvc-data timed out" | \
  ./fasttext predict-prob result/k8s_errors.bin - 3

# Train a kubectl log response classifier with autotune
./fasttext supervised \
  -input examples/kubectl_logs.train \
  -output result/kubectl_logs \
  -autotune-validation examples/kubectl_logs.valid \
  -autotune-duration 10

# Run the full end-to-end demo script
./examples/run_k8s_examples.sh
```

## Beginner Tutorial & Visual Dataset Builder

- **Step-by-step Beginner Guide:** [docs/FASTTEXT_BEGINNER_TUTORIAL.md](docs/FASTTEXT_BEGINNER_TUTORIAL.md) — Explains how fastText works, its math (vectors, averaging, dot products, softmax, loss, learning rate, n-grams, subwords), and real-world uses (school, grocery, fruit rot, email triage, error logs) in plain middle-school-level language.
- **HTML Dataset Builder Tool:** [tools/dataset_builder.html](tools/dataset_builder.html) — Open directly in any browser (no server required). Uses Tailwind CSS, vanilla JS, and `localStorage` to create, verify, test, and export stratified `.train` / `.valid` / `.test` files.

## Tests

```bash
go test -v ./...
```
# gofasttext
