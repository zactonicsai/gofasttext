package ft

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type FastText struct {
	Args    *Args
	Dict    *Dictionary
	Input   Matrix
	Output  Matrix
	Loss    *LossLayer
	Quant   bool
	QOut    bool
	Version int32
}

func NewFastText() *FastText {
	return &FastText{
		Version: FastTextVersion,
	}
}

func (f *FastText) buildLoss() {
	var counts []int64
	if f.Args.Model == ModelSup {
		counts = f.Dict.GetCounts(EntryLabel)
	} else {
		counts = f.Dict.GetCounts(EntryWord)
	}
	f.Loss = NewLossLayer(f.Args.Loss, f.Output, counts, f.Args.Neg, f.Args.Seed)
}

func (f *FastText) SaveModel(path string) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()
	bw := bufio.NewWriterSize(file, 256*1024)
	if err := f.SaveToWriter(bw); err != nil {
		return err
	}
	return bw.Flush()
}

func (f *FastText) SaveToWriter(w io.Writer) error {
	if err := binary.Write(w, binary.LittleEndian, FastTextMagic); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, FastTextVersion); err != nil {
		return err
	}
	if err := f.Args.Save(w); err != nil {
		return err
	}
	if err := f.Dict.Save(w); err != nil {
		return err
	}
	var qi uint8
	if f.Quant {
		qi = 1
	}
	if err := binary.Write(w, binary.LittleEndian, qi); err != nil {
		return err
	}
	if err := f.Input.Save(w); err != nil {
		return err
	}
	var qo uint8
	if f.QOut {
		qo = 1
	}
	if err := binary.Write(w, binary.LittleEndian, qo); err != nil {
		return err
	}
	if err := f.Output.Save(w); err != nil {
		return err
	}
	return nil
}

func LoadModel(path string) (*FastText, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	return LoadFromReader(bufio.NewReaderSize(file, 256*1024))
}

func LoadFromReader(r io.Reader) (*FastText, error) {
	br, ok := r.(*bufio.Reader)
	if !ok {
		br = bufio.NewReaderSize(r, 256*1024)
	}
	var magic, version int32
	if err := binary.Read(br, binary.LittleEndian, &magic); err != nil {
		return nil, err
	}
	if err := binary.Read(br, binary.LittleEndian, &version); err != nil {
		return nil, err
	}
	if magic != FastTextMagic {
		return nil, fmt.Errorf("invalid model magic %d (expected %d)", magic, FastTextMagic)
	}
	if version > FastTextVersion {
		return nil, fmt.Errorf("unsupported model version %d (max %d)", version, FastTextVersion)
	}

	ftModel := NewFastText()
	ftModel.Version = version
	ftModel.Args = NewDefaultArgs(ModelSup)
	if err := ftModel.Args.Load(br); err != nil {
		return nil, err
	}
	ftModel.Dict = NewDictionary(ftModel.Args)
	if err := ftModel.Dict.LoadBuffered(br); err != nil {
		return nil, err
	}

	var qi uint8
	if err := binary.Read(br, binary.LittleEndian, &qi); err != nil {
		return nil, err
	}
	ftModel.Quant = qi != 0
	if ftModel.Quant {
		qm, err := LoadQuantMatrix(br)
		if err != nil {
			return nil, err
		}
		ftModel.Input = qm
	} else {
		dm, err := LoadDenseMatrix(br)
		if err != nil {
			return nil, err
		}
		ftModel.Input = dm
	}

	if !ftModel.Quant && ftModel.Dict.PruneIdxSize >= 0 {
		return nil, fmt.Errorf("invalid model file: pruned dictionary without quantization")
	}

	var qo uint8
	if err := binary.Read(br, binary.LittleEndian, &qo); err != nil {
		return nil, err
	}
	ftModel.QOut = qo != 0
	if ftModel.Quant && ftModel.QOut {
		qm, err := LoadQuantMatrix(br)
		if err != nil {
			return nil, err
		}
		ftModel.Output = qm
	} else {
		dm, err := LoadDenseMatrix(br)
		if err != nil {
			return nil, err
		}
		ftModel.Output = dm
	}

	ftModel.buildLoss()
	return ftModel, nil
}

func (f *FastText) GetWordVector(word string) []float32 {
	vec := make([]float32, f.Args.Dim)
	ngrams, _ := f.Dict.GetSubwordsForWord(word)
	if len(ngrams) == 0 {
		return vec
	}
	for _, id := range ngrams {
		if id >= 0 && int64(id) < f.Input.Rows() {
			f.Input.AddRowToVector(vec, int64(id), 1.0/float32(len(ngrams)))
		}
	}
	return vec
}

func (f *FastText) GetSentenceVector(text string) []float32 {
	svec := make([]float32, f.Args.Dim)
	if f.Args.Model == ModelSup {
		tokens, _ := f.Dict.ParseTextFeatures(text)
		if len(tokens) == 0 {
			return svec
		}
		for _, id := range tokens {
			if id >= 0 && int64(id) < f.Input.Rows() {
				f.Input.AddRowToVector(svec, int64(id), 1.0/float32(len(tokens)))
			}
		}
		return svec
	}

	words := strings.Fields(text)
	if len(words) == 0 {
		return svec
	}
	count := 0
	for _, w := range words {
		wv := f.GetWordVector(w)
		var norm float64
		for _, val := range wv {
			norm += float64(val) * float64(val)
		}
		norm = math.Sqrt(norm)
		if norm > 0 {
			inv := float32(1.0 / norm)
			for d := range svec {
				svec[d] += wv[d] * inv
			}
			count++
		}
	}
	if count > 0 {
		inv := 1.0 / float32(count)
		for d := range svec {
			svec[d] *= inv
		}
	}
	return svec
}

func (f *FastText) SaveVectors(path string) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()
	bw := bufio.NewWriterSize(file, 128*1024)
	fmt.Fprintf(bw, "%d %d\n", f.Dict.NWords, f.Args.Dim)
	for i := int32(0); i < f.Dict.NWords; i++ {
		word := f.Dict.Words[i].Word
		vec := f.GetWordVector(word)
		bw.WriteString(word)
		for _, v := range vec {
			bw.WriteByte(' ')
			bw.WriteString(strconv.FormatFloat(float64(v), 'g', 5, 32))
		}
		bw.WriteString(" \n")
	}
	return bw.Flush()
}

type LabelPrediction struct {
	Label string
	Prob  float32
}

func (f *FastText) PredictText(text string, k int, threshold float32) ([]LabelPrediction, error) {
	if k <= 0 {
		k = 1
	}
	words, _ := f.Dict.ParseTextFeatures(text)
	if len(words) == 0 {
		return nil, nil
	}
	state := NewModelState(f.Args.Dim, f.Output.Rows(), 1)
	ComputeHidden(f.Input, words, state.Hidden)
	preds := f.Loss.Predict(k, threshold, state)
	res := make([]LabelPrediction, 0, len(preds))
	for _, p := range preds {
		lbl, err := f.Dict.GetLabel(p.Label)
		if err != nil {
			continue
		}
		res = append(res, LabelPrediction{Label: lbl, Prob: p.Prob})
	}
	return res, nil
}

type ClassMetrics struct {
	Gold      int64
	Predicted int64
	TruePos   int64
}

func (cm ClassMetrics) Precision() float64 {
	if cm.Predicted == 0 {
		return 0.0
	}
	return float64(cm.TruePos) / float64(cm.Predicted)
}

func (cm ClassMetrics) Recall() float64 {
	if cm.Gold == 0 {
		return 0.0
	}
	return float64(cm.TruePos) / float64(cm.Gold)
}

func (cm ClassMetrics) F1() float64 {
	p := cm.Precision()
	r := cm.Recall()
	if p+r == 0 {
		return 0.0
	}
	return 2 * p * r / (p + r)
}

type EvalMeter struct {
	NExamples int64
	GoldTotal int64
	PredTotal int64
	TruePos   int64
	PerLabel  map[int32]*ClassMetrics
}

func (m *EvalMeter) Precision() float64 {
	if m.PredTotal == 0 {
		return 0
	}
	return float64(m.TruePos) / float64(m.PredTotal)
}

func (m *EvalMeter) Recall() float64 {
	if m.GoldTotal == 0 {
		return 0
	}
	return float64(m.TruePos) / float64(m.GoldTotal)
}

func (m *EvalMeter) F1() float64 {
	p := m.Precision()
	r := m.Recall()
	if p+r == 0 {
		return 0
	}
	return 2 * p * r / (p + r)
}

func (m *EvalMeter) MacroF1() float64 {
	if len(m.PerLabel) == 0 {
		return 0
	}
	var sum float64
	var cnt int
	for _, cm := range m.PerLabel {
		if cm.Gold > 0 || cm.Predicted > 0 {
			sum += cm.F1()
			cnt++
		}
	}
	if cnt == 0 {
		return 0
	}
	return sum / float64(cnt)
}

func (f *FastText) Evaluate(r io.Reader, k int, threshold float32) (*EvalMeter, error) {
	if k <= 0 {
		k = 1
	}
	br := bufio.NewReaderSize(r, 64*1024)
	meter := &EvalMeter{
		PerLabel: make(map[int32]*ClassMetrics, f.Dict.NLabels),
	}
	for i := int32(0); i < f.Dict.NLabels; i++ {
		meter.PerLabel[i] = &ClassMetrics{}
	}

	state := NewModelState(f.Args.Dim, f.Output.Rows(), 1)
	for {
		words, labels, _, err := f.Dict.GetLine(br, state.Rng)
		if err != nil {
			if err == io.EOF {
				break
			}
			return nil, err
		}
		if len(labels) == 0 || len(words) == 0 {
			continue
		}
		meter.NExamples++
		meter.GoldTotal += int64(len(labels))
		goldSet := make(map[int32]bool, len(labels))
		for _, lid := range labels {
			goldSet[lid] = true
			meter.PerLabel[lid].Gold++
		}

		ComputeHidden(f.Input, words, state.Hidden)
		preds := f.Loss.Predict(k, threshold, state)
		meter.PredTotal += int64(len(preds))
		for _, p := range preds {
			cm := meter.PerLabel[p.Label]
			if cm != nil {
				cm.Predicted++
			}
			if goldSet[p.Label] {
				meter.TruePos++
				if cm != nil {
					cm.TruePos++
				}
			}
		}
	}
	return meter, nil
}

func PrintEvalGlobal(w io.Writer, meter *EvalMeter, k int) {
	fmt.Fprintf(w, "N\t%d\n", meter.NExamples)
	fmt.Fprintf(w, "P@%d\t%s\n", k, strconv.FormatFloat(meter.Precision(), 'g', 3, 64))
	fmt.Fprintf(w, "R@%d\t%s\n", k, strconv.FormatFloat(meter.Recall(), 'g', 3, 64))
}

func PrintEvalLabels(w io.Writer, f *FastText, meter *EvalMeter, k int) {
	for i := int32(0); i < f.Dict.NLabels; i++ {
		lbl, _ := f.Dict.GetLabel(i)
		cm := meter.PerLabel[i]
		fmt.Fprintf(w, "F1-Score : %.6f  Precision : %.6f  Recall : %.6f   %s\n",
			cm.F1(), cm.Precision(), cm.Recall(), lbl)
	}
	PrintEvalGlobal(w, meter, k)
}

func loadPretrainedVectors(dict *Dictionary, args *Args, mat *DenseMatrix) error {
	file, err := os.Open(args.PretrainedVectors)
	if err != nil {
		return err
	}
	defer file.Close()
	sc := bufio.NewScanner(file)
	sc.Buffer(make([]byte, 1024*1024), 10*1024*1024)
	if !sc.Scan() {
		return fmt.Errorf("empty pretrained vectors file")
	}
	hdr := strings.Fields(sc.Text())
	if len(hdr) != 2 {
		return fmt.Errorf("invalid pretrained vectors header")
	}
	dim, err := strconv.Atoi(hdr[1])
	if err != nil || int32(dim) != args.Dim {
		return fmt.Errorf("pretrained vectors dimension mismatch: got %s, want %d", hdr[1], args.Dim)
	}

	// First add any new words from pretrained vectors
	type vecEntry struct {
		word string
		vals []float32
	}
	var entries []vecEntry
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < int(args.Dim)+1 {
			continue
		}
		w := fields[0]
		vals := make([]float32, args.Dim)
		for d := int32(0); d < args.Dim; d++ {
			v, _ := strconv.ParseFloat(fields[1+d], 32)
			vals[d] = float32(v)
		}
		entries = append(entries, vecEntry{word: w, vals: vals})
		if dict.GetId(w) < 0 {
			dict.Add(w)
		}
	}
	dict.Threshold(1, 0)
	dict.InitTableDiscard()
	dict.InitNgrams()

	// Re-allocate input matrix if dictionary grew
	needed := int64(dict.NWords) + int64(args.Bucket)
	if mat.M != needed {
		*mat = *NewDenseMatrix(needed, int64(args.Dim))
		seed := args.Seed
		if seed == 0 {
			seed = 1
		}
		mat.Uniform(1.0/float32(args.Dim), seed)
	}
	for _, e := range entries {
		id := dict.GetId(e.word)
		if id >= 0 && id < dict.NWords {
			copy(mat.RowSlice(int64(id)), e.vals)
		}
	}
	return sc.Err()
}

func Train(args *Args, logOut io.Writer) (*FastText, error) {
	if args.Input == "" {
		return nil, fmt.Errorf("-input is required")
	}
	if args.AutotuneValidation != "" {
		return Autotune(args, logOut)
	}
	ftModel, err := trainCore(args, logOut)
	if err != nil {
		return nil, err
	}
	if args.Output != "" {
		if err := ftModel.SaveModel(args.Output + ".bin"); err != nil {
			return nil, err
		}
		if err := ftModel.SaveVectors(args.Output + ".vec"); err != nil {
			return nil, err
		}
	}
	return ftModel, nil
}

func trainCore(args *Args, logOut io.Writer) (*FastText, error) {
	dataBytes, err := os.ReadFile(args.Input)
	if err != nil {
		return nil, err
	}

	ftModel := NewFastText()
	ftModel.Args = args
	ftModel.Dict = NewDictionary(args)
	if err := ftModel.Dict.ReadFromFile(bytes.NewReader(dataBytes)); err != nil {
		return nil, err
	}
	if args.Model == ModelSup && ftModel.Dict.NLabels == 0 {
		return nil, fmt.Errorf("supervised training dataset %q contains 0 labels starting with %q", args.Input, args.Label)
	}
	if ftModel.Dict.NWords == 0 {
		return nil, fmt.Errorf("training dataset %q contains 0 words meeting minCount=%d", args.Input, args.MinCount)
	}

	if args.Verbose >= 1 && logOut != nil {
		fmt.Fprintf(logOut, "Read %dM words\n", ftModel.Dict.NTokens/1000000)
		fmt.Fprintf(logOut, "Number of words:  %d\n", ftModel.Dict.NWords)
		fmt.Fprintf(logOut, "Number of labels: %d\n", ftModel.Dict.NLabels)
	}

	seed := args.Seed
	if seed == 0 {
		seed = 1
	}

	inRows := int64(ftModel.Dict.NWords) + int64(args.Bucket)
	inMat := NewDenseMatrix(inRows, int64(args.Dim))
	inMat.Uniform(1.0/float32(args.Dim), seed)

	if args.PretrainedVectors != "" {
		if err := loadPretrainedVectors(ftModel.Dict, args, inMat); err != nil {
			return nil, err
		}
	}
	ftModel.Input = inMat

	var outRows int64
	if args.Model == ModelSup {
		outRows = int64(ftModel.Dict.NLabels)
	} else {
		outRows = int64(ftModel.Dict.NWords)
	}
	if args.Loss == LossHS && outRows > 1 {
		// HS uses osz-1 internal binary tree nodes, allocate outRows to stay safe
	}
	outMat := NewDenseMatrix(outRows, int64(args.Dim))
	outMat.Zero()
	ftModel.Output = outMat
	ftModel.buildLoss()

	ftModel.runEpochs(dataBytes, args.Epoch, args.LR, logOut)
	return ftModel, nil
}

func (f *FastText) runEpochs(dataBytes []byte, epochs int32, baseLR float64, logOut io.Writer) {
	if len(dataBytes) == 0 || epochs <= 0 {
		return
	}
	totalTokensGoal := int64(epochs) * f.Dict.NTokens
	if totalTokensGoal <= 0 {
		return
	}

	var allTokens int64
	var lossAccumBits uint64
	var lossCount int64
	start := time.Now()

	addLoss := func(l float64, cnt int64) {
		if cnt <= 0 {
			return
		}
		for {
			oldBits := atomic.LoadUint64(&lossAccumBits)
			newVal := math.Float64frombits(oldBits) + l
			if atomic.CompareAndSwapUint64(&lossAccumBits, oldBits, math.Float64bits(newVal)) {
				break
			}
		}
		atomic.AddInt64(&lossCount, cnt)
	}

	threads := f.Args.Thread
	if threads < 1 {
		threads = 1
	}
	seedBase := f.Args.Seed
	if seedBase == 0 {
		seedBase = 1
	}

	worker := func(threadID int) {
		state := NewModelState(f.Args.Dim, f.Output.Rows(), seedBase+int64(threadID))
		// Offset into dataBytes aligned to newline for multi-thread
		startOff := (len(dataBytes) * threadID) / threads
		if startOff > 0 && startOff < len(dataBytes) {
			for startOff < len(dataBytes) && dataBytes[startOff-1] != '\n' {
				startOff++
			}
			if startOff >= len(dataBytes) {
				startOff = 0
			}
		}

		reader := bytes.NewReader(dataBytes[startOff:])
		br := bufio.NewReaderSize(reader, 64*1024)

		var localTokenCount int64
		var localLoss float64
		var localLossN int64
		lr := float32(baseLR)

		for {
			curTokens := atomic.LoadInt64(&allTokens)
			if curTokens >= totalTokensGoal {
				break
			}

			words, labels, ntoks, err := f.Dict.GetLine(br, state.Rng)
			if err == io.EOF {
				reader.Reset(dataBytes)
				br.Reset(reader)
				continue
			}
			if err != nil {
				break
			}
			localTokenCount += int64(ntoks)

			switch f.Args.Model {
			case ModelSup:
				if len(words) > 0 && len(labels) > 0 {
					tIdx := state.Rng.Intn(len(labels))
					l := UpdateModel(f.Input, f.Loss, words, labels, tIdx, lr, f.Args.Neg, true, state)
					localLoss += float64(l)
					localLossN++
				}
			case ModelCBOW:
				for w := 0; w < len(words); w++ {
					b := 1 + state.Rng.Intn(int(f.Args.WS))
					var bow []int32
					for c := -b; c <= b; c++ {
						if c != 0 && w+c >= 0 && w+c < len(words) {
							ngrams := f.Dict.Words[words[w+c]].Subwords
							bow = append(bow, ngrams...)
						}
					}
					if len(bow) > 0 {
						l := UpdateModel(f.Input, f.Loss, bow, words, w, lr, f.Args.Neg, true, state)
						localLoss += float64(l)
						localLossN++
					}
				}
			case ModelSG:
				for w := 0; w < len(words); w++ {
					b := 1 + state.Rng.Intn(int(f.Args.WS))
					ngrams := f.Dict.Words[words[w]].Subwords
					for c := -b; c <= b; c++ {
						if c != 0 && w+c >= 0 && w+c < len(words) {
							l := UpdateModel(f.Input, f.Loss, ngrams, words, w+c, lr, f.Args.Neg, false, state)
							localLoss += float64(l)
							localLossN++
						}
					}
				}
			}

			if localTokenCount >= int64(f.Args.LRUpdateRate) {
				tot := atomic.AddInt64(&allTokens, localTokenCount)
				localTokenCount = 0
				addLoss(localLoss, localLossN)
				localLoss = 0
				localLossN = 0

				progress := float64(tot) / float64(totalTokensGoal)
				if progress > 1.0 {
					progress = 1.0
				}
				lr = float32(baseLR * (1.0 - progress))
				if lr < 1e-6 {
					lr = 1e-6
				}
			}
		}

		if localTokenCount > 0 {
			atomic.AddInt64(&allTokens, localTokenCount)
		}
		if localLossN > 0 {
			addLoss(localLoss, localLossN)
		}
	}

	if threads == 1 {
		worker(0)
	} else {
		var wg sync.WaitGroup
		for t := 0; t < threads; t++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				worker(id)
			}(t)
		}
		wg.Wait()
	}

	if f.Args.Verbose >= 1 && logOut != nil {
		elapsed := time.Since(start).Seconds()
		if elapsed < 0.001 {
			elapsed = 0.001
		}
		avgLoss := 0.0
		lc := atomic.LoadInt64(&lossCount)
		if lc > 0 {
			avgLoss = math.Float64frombits(atomic.LoadUint64(&lossAccumBits)) / float64(lc)
		}
		wps := int64(float64(totalTokensGoal) / elapsed)
		fmt.Fprintf(logOut, "Progress: 100.0%% words/sec/thread: %7d lr:  0.000000 avg.loss: %9.6f ETA:   0h 0m 0s\n",
			wps/int64(threads), avgLoss)
	}
}

func Autotune(baseArgs *Args, logOut io.Writer) (*FastText, error) {
	validData, err := os.ReadFile(baseArgs.AutotuneValidation)
	if err != nil {
		return nil, fmt.Errorf("failed reading validation set %q: %w", baseArgs.AutotuneValidation, err)
	}

	duration := time.Duration(baseArgs.AutotuneDuration) * time.Second
	if duration <= 0 {
		duration = 10 * time.Second
	}
	deadline := time.Now().Add(duration)
	rng := rand.New(rand.NewSource(baseArgs.Seed + 1337))

	type candidate struct {
		epoch      int32
		lr         float64
		dim        int32
		wordNgrams int32
		minn       int32
		maxn       int32
		bucket     int32
		loss       LossName
	}

	presetCandidates := []candidate{
		{epoch: 25, lr: 0.5, dim: 50, wordNgrams: 2, minn: 3, maxn: 5, bucket: 50000, loss: LossSoftmax},
		{epoch: 35, lr: 0.5, dim: 64, wordNgrams: 2, minn: 3, maxn: 5, bucket: 100000, loss: LossSoftmax},
		{epoch: 30, lr: 0.8, dim: 50, wordNgrams: 3, minn: 3, maxn: 6, bucket: 100000, loss: LossSoftmax},
		{epoch: 40, lr: 0.3, dim: 100, wordNgrams: 2, minn: 2, maxn: 5, bucket: 100000, loss: LossSoftmax},
		{epoch: 20, lr: 0.6, dim: 50, wordNgrams: 2, minn: 0, maxn: 0, bucket: 50000, loss: LossSoftmax},
		{epoch: 30, lr: 0.5, dim: 64, wordNgrams: 2, minn: 3, maxn: 5, bucket: 50000, loss: LossOVA},
	}

	var bestModel *FastText
	bestScore := -1.0
	trial := 0

	if logOut != nil && baseArgs.Verbose >= 1 {
		fmt.Fprintf(logOut, "Autotuning hyperparameters on %s (budget: %ds)...\n",
			baseArgs.AutotuneValidation, baseArgs.AutotuneDuration)
	}

	for {
		if trial > 0 && time.Now().After(deadline) {
			break
		}
		trialArgs := *baseArgs
		trialArgs.Verbose = 0

		var c candidate
		if trial < len(presetCandidates) {
			c = presetCandidates[trial]
		} else {
			epochs := []int32{15, 25, 35, 50}
			lrs := []float64{0.2, 0.4, 0.6, 0.8, 1.0}
			dims := []int32{32, 50, 64, 100}
			wngs := []int32{1, 2, 3}
			minns := []int32{0, 2, 3}
			buckets := []int32{50000, 100000, 200000}
			mn := minns[rng.Intn(len(minns))]
			mx := int32(0)
			if mn > 0 {
				mx = mn + 2 + int32(rng.Intn(2))
			}
			c = candidate{
				epoch:      epochs[rng.Intn(len(epochs))],
				lr:         lrs[rng.Intn(len(lrs))],
				dim:        dims[rng.Intn(len(dims))],
				wordNgrams: wngs[rng.Intn(len(wngs))],
				minn:       mn,
				maxn:       mx,
				bucket:     buckets[rng.Intn(len(buckets))],
				loss:       LossSoftmax,
			}
		}

		trialArgs.Epoch = c.epoch
		trialArgs.LR = c.lr
		trialArgs.Dim = c.dim
		trialArgs.WordNgrams = c.wordNgrams
		trialArgs.Minn = c.minn
		trialArgs.Maxn = c.maxn
		trialArgs.Bucket = c.bucket
		trialArgs.Loss = c.loss

		m, err := trainCore(&trialArgs, nil)
		if err != nil {
			return nil, err
		}

		k := baseArgs.AutotunePreds
		if k <= 0 {
			k = 1
		}
		meter, err := m.Evaluate(bytes.NewReader(validData), k, 0.0)
		if err != nil {
			return nil, err
		}
		score := meter.F1()
		if strings.HasPrefix(strings.ToLower(baseArgs.AutotuneMetric), "f1:") {
			targetLbl := strings.TrimPrefix(baseArgs.AutotuneMetric, "f1:")
			targetLbl = strings.TrimPrefix(targetLbl, "F1:")
			for lid := int32(0); lid < m.Dict.NLabels; lid++ {
				if lbl, _ := m.Dict.GetLabel(lid); lbl == targetLbl {
					score = meter.PerLabel[lid].F1()
					break
				}
			}
		}

		trial++
		if score > bestScore {
			bestScore = score
			bestModel = m
			if logOut != nil && baseArgs.Verbose >= 1 {
				fmt.Fprintf(logOut, "  [Trial %2d] New best validation F1=%.4f (epoch=%d lr=%.2f dim=%d wordNgrams=%d minn=%d maxn=%d)\n",
					trial, bestScore, c.epoch, c.lr, c.dim, c.wordNgrams, c.minn, c.maxn)
			}
		}
		// If we hit perfect 1.0000 after trying at least 3 presets, stop early if little budget remains
		if bestScore >= 0.999999 && trial >= 3 {
			break
		}
	}

	if bestModel == nil {
		return nil, fmt.Errorf("autotune produced no valid model")
	}
	if baseArgs.Output != "" {
		if err := bestModel.SaveModel(baseArgs.Output + ".bin"); err != nil {
			return nil, err
		}
		if err := bestModel.SaveVectors(baseArgs.Output + ".vec"); err != nil {
			return nil, err
		}
	}
	return bestModel, nil
}

func Quantize(qArgs *Args, logOut io.Writer) error {
	if qArgs.Output == "" {
		return fmt.Errorf("-output is required for quantize")
	}
	binPath := qArgs.Output + ".bin"
	ftModel, err := LoadModel(binPath)
	if err != nil {
		return fmt.Errorf("failed loading %s: %w", binPath, err)
	}
	if ftModel.Args.Model != ModelSup {
		return fmt.Errorf("for now, only supervised models can be quantized")
	}
	inDense, ok := ftModel.Input.(*DenseMatrix)
	if !ok {
		return fmt.Errorf("model is already quantized")
	}

	if qArgs.Cutoff > 0 && int64(qArgs.Cutoff) < inDense.Rows() {
		idx := SelectTopRowsByNorm(inDense, ftModel.Dict.NWords, qArgs.Cutoff)
		ftModel.Dict.Prune(idx)
		inDense = inDense.SelectRows(idx)
		ftModel.Input = inDense
		if qArgs.Retrain && qArgs.Input != "" {
			dataBytes, err := os.ReadFile(qArgs.Input)
			if err != nil {
				return err
			}
			ftModel.Args.Thread = qArgs.Thread
			ftModel.runEpochs(dataBytes, qArgs.Epoch, qArgs.LR, logOut)
		}
	}

	dsub := qArgs.DSub
	if dsub <= 0 {
		dsub = 2
	}
	seed := qArgs.Seed
	if seed == 0 {
		seed = 42
	}
	ftModel.Input = NewQuantMatrix(inDense, dsub, qArgs.QNorm, seed)
	ftModel.Quant = true

	if qArgs.QOut {
		if outDense, ok := ftModel.Output.(*DenseMatrix); ok {
			ftModel.Output = NewQuantMatrix(outDense, dsub, qArgs.QNorm, seed+7)
			ftModel.QOut = true
			ftModel.buildLoss()
		}
	}

	return ftModel.SaveModel(qArgs.Output + ".ftz")
}

type Neighbor struct {
	Word  string
	Score float32
}

func cosineSimilarity(a, b []float32) float32 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return float32(dot / (math.Sqrt(na) * math.Sqrt(nb)))
}

func (f *FastText) NearestNeighbors(query string, k int) []Neighbor {
	if k <= 0 {
		k = 10
	}
	qv := f.GetWordVector(query)
	ban := map[string]bool{query: true, EOS: true}
	return f.findNearestToVec(qv, ban, k)
}

func (f *FastText) Analogies(wA, wB, wC string, k int) []Neighbor {
	if k <= 0 {
		k = 10
	}
	vA := f.GetWordVector(wA)
	vB := f.GetWordVector(wB)
	vC := f.GetWordVector(wC)

	norm := func(v []float32) {
		var s float64
		for _, x := range v {
			s += float64(x) * float64(x)
		}
		if s > 0 {
			inv := float32(1.0 / math.Sqrt(s))
			for i := range v {
				v[i] *= inv
			}
		}
	}
	norm(vA)
	norm(vB)
	norm(vC)

	q := make([]float32, len(vA))
	for i := range q {
		q[i] = vB[i] - vA[i] + vC[i]
	}
	ban := map[string]bool{wA: true, wB: true, wC: true, EOS: true}
	return f.findNearestToVec(q, ban, k)
}

func (f *FastText) findNearestToVec(qv []float32, ban map[string]bool, k int) []Neighbor {
	var res []Neighbor
	for i := int32(0); i < f.Dict.NWords; i++ {
		w := f.Dict.Words[i].Word
		if ban[w] {
			continue
		}
		wv := f.GetWordVector(w)
		sim := cosineSimilarity(qv, wv)
		res = append(res, Neighbor{Word: w, Score: sim})
	}
	sort.Slice(res, func(i, j int) bool { return res[i].Score > res[j].Score })
	if len(res) > k {
		res = res[:k]
	}
	return res
}

func (f *FastText) Dump(w io.Writer, option string) error {
	switch option {
	case "args":
		fmt.Fprintf(w, "dim %d\nws %d\nepoch %d\nminCount %d\nneg %d\nwordNgrams %d\nloss %d\nmodel %d\nbucket %d\nminn %d\nmaxn %d\nlrUpdateRate %d\nt %g\n",
			f.Args.Dim, f.Args.WS, f.Args.Epoch, f.Args.MinCount, f.Args.Neg, f.Args.WordNgrams,
			f.Args.Loss, f.Args.Model, f.Args.Bucket, f.Args.Minn, f.Args.Maxn, f.Args.LRUpdateRate, f.Args.T)
	case "dict":
		fmt.Fprintf(w, "%d %d %d\n", f.Dict.NWords, f.Dict.NLabels, f.Dict.NTokens)
		for _, e := range f.Dict.Words {
			tStr := "word"
			if e.Type == EntryLabel {
				tStr = "label"
			}
			fmt.Fprintf(w, "%s %d %s\n", e.Word, e.Count, tStr)
		}
	case "input":
		fmt.Fprintln(w, DumpMatrixSummary(f.Input))
	case "output":
		fmt.Fprintln(w, DumpMatrixSummary(f.Output))
	default:
		return fmt.Errorf("unknown dump option %q (expected args, dict, input, or output)", option)
	}
	return nil
}
