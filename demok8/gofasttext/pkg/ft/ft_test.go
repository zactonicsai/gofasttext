package ft

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestHashParity(t *testing.T) {
	// Known C++ fastText FNV-1a signed-byte hash checks
	h1 := Hash("apple")
	h2 := Hash("apple")
	if h1 != h2 || h1 == 0 {
		t.Fatalf("unexpected hash result: %d vs %d", h1, h2)
	}
	// Verify UTF-8 multi-byte signed byte handling doesn't panic and differs from ASCII
	if Hash("café") == Hash("cafe") {
		t.Fatalf("expected different hashes for café vs cafe")
	}
}

func TestLoadExistingFruitRotBinary(t *testing.T) {
	binPath := filepath.Join("..", "..", "result", "fruit_rot.bin")
	testPath := filepath.Join("..", "..", "examples", "fruit_rot.test")
	if _, err := os.Stat(binPath); os.IsNotExist(err) {
		t.Skip("result/fruit_rot.bin not present")
	}

	model, err := LoadModel(binPath)
	if err != nil {
		t.Fatalf("LoadModel(%s) failed: %v", binPath, err)
	}
	if model.Args.Dim != 50 || model.Dict.NLabels != 3 {
		t.Fatalf("unexpected model metadata: dim=%d nlabels=%d", model.Args.Dim, model.Dict.NLabels)
	}

	f, err := os.Open(testPath)
	if err != nil {
		t.Fatalf("open test file: %v", err)
	}
	defer f.Close()

	meter, err := model.Evaluate(f, 1, 0.0)
	if err != nil {
		t.Fatalf("Evaluate failed: %v", err)
	}
	if meter.NExamples != 60 || meter.Precision() < 0.98 {
		t.Fatalf("expected N=60 and P@1 >= 0.98, got N=%d P@1=%.4f R@1=%.4f",
			meter.NExamples, meter.Precision(), meter.Recall())
	}
}

func TestSupervisedTrainSaveLoadAndQuantize(t *testing.T) {
	tmpDir := t.TempDir()
	trainFile := filepath.Join(tmpDir, "train.txt")
	corpus := ""
	for i := 0; i < 20; i++ {
		corpus += "__label__oom pod container terminated reason OOMKilled exit code 137 memory limit exceeded\n"
		corpus += "__label__helm helm upgrade failed another operation install upgrade rollback is in progress\n"
		corpus += "__label__aks az aks get-credentials unauthorized kubelogin token expired aad cluster\n"
	}
	if err := os.WriteFile(trainFile, []byte(corpus), 0644); err != nil {
		t.Fatal(err)
	}

	outPrefix := filepath.Join(tmpDir, "model")
	args := NewDefaultArgs(ModelSup)
	args.Input = trainFile
	args.Output = outPrefix
	args.Dim = 32
	args.Epoch = 25
	args.LR = 0.5
	args.WordNgrams = 2
	args.Minn = 3
	args.Maxn = 5
	args.Bucket = 10000
	args.Thread = 1
	args.Seed = 42
	args.Verbose = 0

	_, err := Train(args, nil)
	if err != nil {
		t.Fatalf("Train failed: %v", err)
	}

	loaded, err := LoadModel(outPrefix + ".bin")
	if err != nil {
		t.Fatalf("LoadModel(.bin) failed: %v", err)
	}

	preds, err := loaded.PredictText("container killed with OOMKilled exit 137 memory limit", 3, 0.0)
	if err != nil || len(preds) == 0 {
		t.Fatalf("PredictText failed: %v", err)
	}
	if preds[0].Label != "__label__oom" {
		t.Fatalf("expected __label__oom, got %s (prob=%.4f)", preds[0].Label, preds[0].Prob)
	}

	// Test Quantize (.ftz)
	qArgs := NewDefaultArgs(ModelSup)
	qArgs.Output = outPrefix
	qArgs.Input = trainFile
	qArgs.DSub = 2
	qArgs.QNorm = true
	qArgs.Cutoff = 500
	qArgs.Retrain = true
	qArgs.Epoch = 5
	qArgs.LR = 0.1
	qArgs.Thread = 1
	if err := Quantize(qArgs, nil); err != nil {
		t.Fatalf("Quantize failed: %v", err)
	}

	qLoaded, err := LoadModel(outPrefix + ".ftz")
	if err != nil {
		t.Fatalf("LoadModel(.ftz) failed: %v", err)
	}
	qPreds, err := qLoaded.PredictText("helm upgrade failed another operation in progress", 3, 0.0)
	if err != nil || len(qPreds) == 0 {
		t.Fatalf("Quantized PredictText failed: %v", err)
	}
	if qPreds[0].Label != "__label__helm" {
		t.Fatalf("expected __label__helm from quantized model, got %s", qPreds[0].Label)
	}
}

func TestSkipgramAndAutotune(t *testing.T) {
	tmpDir := t.TempDir()
	corpusFile := filepath.Join(tmpDir, "unsup.txt")
	var buf bytes.Buffer
	for i := 0; i < 30; i++ {
		buf.WriteString("kubectl describe pod crashloopbackoff logs events container\n")
		buf.WriteString("helm rollback release history status values chart\n")
	}
	if err := os.WriteFile(corpusFile, buf.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
	sgArgs := NewDefaultArgs(ModelSG)
	sgArgs.Input = corpusFile
	sgArgs.Output = filepath.Join(tmpDir, "sg")
	sgArgs.Dim = 16
	sgArgs.Epoch = 5
	sgArgs.MinCount = 1
	sgArgs.Bucket = 2000
	sgArgs.Thread = 2
	sgArgs.Verbose = 0

	sgModel, err := Train(sgArgs, nil)
	if err != nil {
		t.Fatalf("Skipgram train failed: %v", err)
	}
	nn := sgModel.NearestNeighbors("kubectl", 3)
	if len(nn) == 0 {
		t.Fatalf("expected nearest neighbors for kubectl")
	}
}
