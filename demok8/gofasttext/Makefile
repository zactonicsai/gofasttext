.PHONY: build test clean run-examples run-fruit-example train-fruit test-fruit

BINARY := fasttext

build:
	go build -o $(BINARY) ./cmd/fasttext

test:
	go test -v ./...

run-examples: build
	./examples/run_k8s_examples.sh

train-fruit: build
	./examples/train_fruit_rot.sh

test-fruit: build
	./examples/test_fruit_rot.sh

run-fruit-example: build
	./examples/train_fruit_rot.sh
	./examples/test_fruit_rot.sh

clean:
	rm -f $(BINARY)
	rm -rf result
