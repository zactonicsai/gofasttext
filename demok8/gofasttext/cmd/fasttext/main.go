package main

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/facebookresearch/fastText/go/pkg/ft"
)

func printUsage() {
	fmt.Fprintln(os.Stderr, `usage: fasttext <command> <args>

The commands supported by fasttext (Go) are:

  supervised              train a supervised classifier
  quantize                quantize a model to reduce memory usage
  test                    evaluate a supervised classifier
  test-label              print precision, recall, and F1 scores for each label
  predict                 predict most likely labels
  predict-prob            predict most likely labels with probabilities
  skipgram                train a skipgram word representation model
  cbow                    train a cbow word representation model
  print-word-vectors      print word vectors given a trained model
  print-sentence-vectors  print sentence vectors given a trained model
  print-ngrams            print subword n-grams given a trained model and word
  nn                      query for nearest neighbors
  analogies               query for analogies
  dump                    dump arguments,dictionary,input/output vectors`)
}

func printTrainHelp(cmd string) {
	fmt.Fprintf(os.Stderr, `usage: fasttext %s -input <file> -output <prefix> [options]

Options:
  -input                 training file path
  -output                output file path prefix (<prefix>.bin, <prefix>.vec)
  -lr                    learning rate [0.1 for supervised, 0.05 otherwise]
  -lrUpdateRate          change the rate of updates for the learning rate [100]
  -dim                   size of word vectors [100]
  -ws                    size of the context window [5]
  -epoch                 number of epochs [5]
  -minCount              minimal number of word occurrences [1 for supervised, 5 otherwise]
  -minCountLabel         minimal number of label occurrences [0]
  -neg                   number of negatives sampled [5]
  -wordNgrams            max length of word ngram [1]
  -loss                  loss function {ns, hs, softmax, ova} [softmax]
  -bucket                number of buckets [2000000]
  -minn                  min length of char ngram [0 for supervised, 3 otherwise]
  -maxn                  max length of char ngram [0 for supervised, 6 otherwise]
  -thread                number of threads [4]
  -t                     sampling threshold [0.0001]
  -label                 labels prefix [__label__]
  -verbose               verbosity level [2]
  -pretrainedVectors     pretrained word vectors for supervised learning []
  -seed                  random number generator seed [0]
  -autotune-validation   validation file to be used foroshi autotuning
  -autotune-duration     maximum duration in seconds for autotuning [300]
  -autotune-metric       metric objective {f1, f1:labelname} [f1]
  -autotune-predictions  number of predictions used for evaluation [1]
`, cmd)
}

func openInputOrStdin(path string) (io.ReadCloser, error) {
	if path == "-" {
		return io.NopCloser(os.Stdin), nil
	}
	return os.Open(path)
}

func parseKAndThreshold(args []string) (int, float32, error) {
	k := 1
	threshold := float32(0.0)
	if len(args) >= 1 {
		v, err := strconv.Atoi(args[0])
		if err != nil {
			return 0, 0, fmt.Errorf("invalid k %q: %w", args[0], err)
		}
		k = v
	}
	if len(args) >= 2 {
		v, err := strconv.ParseFloat(args[1], 32)
		if err != nil {
			return 0, 0, fmt.Errorf("invalid threshold %q: %w", args[1], err)
		}
		threshold = float32(v)
	}
	return k, threshold, nil
}

func runTrainCommand(cmd string, model ft.ModelName, cliArgs []string) int {
	if len(cliArgs) == 0 {
		printTrainHelp(cmd)
		return 1
	}
	args, err := ft.ParseArgs(model, cliArgs)
	if err != nil {
		printTrainHelp(cmd)
		if err.Error() != "help requested" {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			return 1
		}
		return 0
	}
	if args.Input == "" || args.Output == "" {
		printTrainHelp(cmd)
		fmt.Fprintln(os.Stderr, "Error: both -input and -output are required")
		return 1
	}
	if _, err := ft.Train(args, os.Stderr); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	return 0
}

func runQuantize(cliArgs []string) int {
	args, err := ft.ParseArgs(ft.ModelSup, cliArgs)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	if err := ft.Quantize(args, os.Stderr); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	return 0
}

func runTest(withLabels bool, cliArgs []string) int {
	if len(cliArgs) < 2 {
		cmd := "test"
		if withLabels {
			cmd = "test-label"
		}
		fmt.Fprintf(os.Stderr, "usage: fasttext %s <model> <test-data> [<k>] [<threshold>]\n", cmd)
		return 1
	}
	model, err := ft.LoadModel(cliArgs[0])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error loading model: %v\n", err)
		return 1
	}
	rc, err := openInputOrStdin(cliArgs[1])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error opening test data: %v\n", err)
		return 1
	}
	defer rc.Close()

	k, threshold, err := parseKAndThreshold(cliArgs[2:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	meter, err := model.Evaluate(rc, k, threshold)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error evaluating: %v\n", err)
		return 1
	}
	if withLabels {
		ft.PrintEvalLabels(os.Stdout, model, meter, k)
	} else {
		ft.PrintEvalGlobal(os.Stdout, meter, k)
	}
	return 0
}

func runPredict(withProb bool, cliArgs []string) int {
	if len(cliArgs) < 2 {
		cmd := "predict"
		if withProb {
			cmd = "predict-prob"
		}
		fmt.Fprintf(os.Stderr, "usage: fasttext %s <model> <test-data|-> [<k>] [<threshold>]\n", cmd)
		return 1
	}
	model, err := ft.LoadModel(cliArgs[0])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error loading model: %v\n", err)
		return 1
	}
	rc, err := openInputOrStdin(cliArgs[1])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error opening input: %v\n", err)
		return 1
	}
	defer rc.Close()

	k, threshold, err := parseKAndThreshold(cliArgs[2:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}

	sc := bufio.NewScanner(rc)
	sc.Buffer(make([]byte, 256*1024), 4*1024*1024)
	bw := bufio.NewWriter(os.Stdout)
	defer bw.Flush()

	for sc.Scan() {
		line := sc.Text()
		preds, err := model.PredictText(line, k, threshold)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error predicting: %v\n", err)
			return 1
		}
		for i, p := range preds {
			if i > 0 {
				bw.WriteByte(' ')
			}
			if withProb {
				fmt.Fprintf(bw, "%s %.6f", p.Label, p.Prob)
			} else {
				bw.WriteString(p.Label)
			}
		}
		bw.WriteByte('\n')
		bw.Flush()
	}
	if err := sc.Err(); err != nil {
		fmt.Fprintf(os.Stderr, "Error reading input: %v\n", err)
		return 1
	}
	return 0
}

func runPrintWordVectors(cliArgs []string) int {
	if len(cliArgs) < 1 {
		fmt.Fprintln(os.Stderr, "usage: fasttext print-word-vectors <model>")
		return 1
	}
	model, err := ft.LoadModel(cliArgs[0])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	sc := bufio.NewScanner(os.Stdin)
	sc.Split(bufio.ScanWords)
	bw := bufio.NewWriter(os.Stdout)
	defer bw.Flush()
	for sc.Scan() {
		w := sc.Text()
		vec := model.GetWordVector(w)
		bw.WriteString(w)
		for _, v := range vec {
			fmt.Fprintf(bw, " %.5f", v)
		}
		bw.WriteByte('\n')
	}
	return 0
}

func runPrintSentenceVectors(cliArgs []string) int {
	if len(cliArgs) < 1 {
		fmt.Fprintln(os.Stderr, "usage: fasttext print-sentence-vectors <model>")
		return 1
	}
	model, err := ft.LoadModel(cliArgs[0])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	sc := bufio.NewScanner(os.Stdin)
	bw := bufio.NewWriter(os.Stdout)
	defer bw.Flush()
	for sc.Scan() {
		vec := model.GetSentenceVector(sc.Text())
		for i, v := range vec {
			if i > 0 {
				bw.WriteByte(' ')
			}
			fmt.Fprintf(bw, "%.5f", v)
		}
		bw.WriteByte('\n')
	}
	return 0
}

func runPrintNgrams(cliArgs []string) int {
	if len(cliArgs) < 2 {
		fmt.Fprintln(os.Stderr, "usage: fasttext print-ngrams <model> <word>")
		return 1
	}
	model, err := ft.LoadModel(cliArgs[0])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	ids, strs := model.Dict.GetSubwordsForWord(cliArgs[1])
	for idx, id := range ids {
		vec := make([]float32, model.Args.Dim)
		if id >= 0 && int64(id) < model.Input.Rows() {
			model.Input.AddRowToVector(vec, int64(id), 1.0)
		}
		fmt.Print(strs[idx])
		for _, v := range vec {
			fmt.Printf(" %.5f", v)
		}
		fmt.Println()
	}
	return 0
}

func runNN(cliArgs []string) int {
	if len(cliArgs) < 1 {
		fmt.Fprintln(os.Stderr, "usage: fasttext nn <model> [<k>]")
		return 1
	}
	model, err := ft.LoadModel(cliArgs[0])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	k := 10
	if len(cliArgs) >= 2 {
		if parsed, err := strconv.Atoi(cliArgs[1]); err == nil {
			k = parsed
		}
	}
	sc := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("Query word? ")
		if !sc.Scan() {
			break
		}
		q := strings.TrimSpace(sc.Text())
		if q == "" {
			continue
		}
		for _, n := range model.NearestNeighbors(q, k) {
			fmt.Printf("%s %.6f\n", n.Word, n.Score)
		}
	}
	return 0
}

func runAnalogies(cliArgs []string) int {
	if len(cliArgs) < 1 {
		fmt.Fprintln(os.Stderr, "usage: fasttext analogies <model> [<k>]")
		return 1
	}
	model, err := ft.LoadModel(cliArgs[0])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	k := 10
	if len(cliArgs) >= 2 {
		if parsed, err := strconv.Atoi(cliArgs[1]); err == nil {
			k = parsed
		}
	}
	sc := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("Query triplet (A - B + C)? ")
		if !sc.Scan() {
			break
		}
		parts := strings.Fields(sc.Text())
		if len(parts) != 3 {
			continue
		}
		for _, n := range model.Analogies(parts[0], parts[1], parts[2], k) {
			fmt.Printf("%s %.6f\n", n.Word, n.Score)
		}
	}
	return 0
}

func runDump(cliArgs []string) int {
	if len(cliArgs) < 2 {
		fmt.Fprintln(os.Stderr, "usage: fasttext dump <model> <args|dict|input|output>")
		return 1
	}
	model, err := ft.LoadModel(cliArgs[0])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	if err := model.Dump(os.Stdout, cliArgs[1]); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	return 0
}

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}
	cmd := os.Args[1]
	rest := os.Args[2:]

	var code int
	switch cmd {
	case "supervised":
		code = runTrainCommand("supervised", ft.ModelSup, rest)
	case "skipgram":
		code = runTrainCommand("skipgram", ft.ModelSG, rest)
	case "cbow":
		code = runTrainCommand("cbow", ft.ModelCBOW, rest)
	case "quantize":
		code = runQuantize(rest)
	case "test":
		code = runTest(false, rest)
	case "test-label":
		code = runTest(true, rest)
	case "predict":
		code = runPredict(false, rest)
	case "predict-prob":
		code = runPredict(true, rest)
	case "print-word-vectors":
		code = runPrintWordVectors(rest)
	case "print-sentence-vectors":
		code = runPrintSentenceVectors(rest)
	case "print-ngrams":
		code = runPrintNgrams(rest)
	case "nn":
		code = runNN(rest)
	case "analogies":
		code = runAnalogies(rest)
	case "dump":
		code = runDump(rest)
	case "-h", "--help", "help":
		printUsage()
		code = 0
	default:
		fmt.Fprintf(os.Stderr, "Unknown command: %s\n\n", cmd)
		printUsage()
		code = 1
	}
	os.Exit(code)
}
