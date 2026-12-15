.PHONY: build train train-autotune train-quantize verify test demo list list-kubectl list-helm list-aks clean

build:
	./scripts/build.sh

train:
	./scripts/train.sh

train-autotune:
	./scripts/train.sh --autotune 15

train-quantize:
	./scripts/train.sh --quantize

verify:
	./scripts/verify_model.sh

test: build train verify

demo:
	./k8s-debug.sh --file samples/sample_inputs.txt

list:
	./k8s-debug.sh --list all

list-kubectl:
	./k8s-debug.sh --list kubectl

list-helm:
	./k8s-debug.sh --list helm

list-aks:
	./k8s-debug.sh --list az-aks

clean:
	rm -rf models
	rm -f gofasttext/fasttext
