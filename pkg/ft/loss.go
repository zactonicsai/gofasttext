package ft

import (
	"math"
	"math/rand"
	"sort"
)

const (
	sigmoidTableSize = 512
	maxSigmoid       = 8.0
	logTableSize     = 512
	negTableSize     = 10000000
)

var (
	tSigmoid [sigmoidTableSize + 1]float32
	tLog     [logTableSize + 1]float32
)

func init() {
	for i := 0; i <= sigmoidTableSize; i++ {
		x := float64(i*2*maxSigmoid)/float64(sigmoidTableSize) - maxSigmoid
		tSigmoid[i] = float32(1.0 / (1.0 + math.Exp(-x)))
	}
	for i := 0; i <= logTableSize; i++ {
		x := (float64(i) + 1e-5) / float64(logTableSize)
		tLog[i] = float32(math.Log(x))
	}
}

func FastSigmoid(x float32) float32 {
	if x < -maxSigmoid {
		return 0.0
	}
	if x > maxSigmoid {
		return 1.0
	}
	idx := int((x + maxSigmoid) * float32(sigmoidTableSize) / (2 * maxSigmoid))
	if idx < 0 {
		idx = 0
	} else if idx > sigmoidTableSize {
		idx = sigmoidTableSize
	}
	return tSigmoid[idx]
}

func FastLog(x float32) float32 {
	if x > 1.0 {
		return 0.0
	}
	if x <= 1e-7 {
		return float32(math.Log(1e-7))
	}
	idx := int(x * float32(logTableSize))
	if idx > logTableSize {
		idx = logTableSize
	}
	return tLog[idx]
}

type Prediction struct {
	Prob  float32
	Label int32
}

type ModelState struct {
	Hidden []float32
	Output []float32
	Grad   []float32
	Rng    *rand.Rand
}

func NewModelState(dim int32, osz int64, seed int64) *ModelState {
	return &ModelState{
		Hidden: make([]float32, dim),
		Output: make([]float32, osz),
		Grad:   make([]float32, dim),
		Rng:    rand.New(rand.NewSource(seed)),
	}
}

type hsNode struct {
	parent int32
	left   int32
	right  int32
	count  int64
	binary bool
}

type LossLayer struct {
	Type      LossName
	WO        Matrix
	Negatives []int32
	NegPos    uint64
	Paths     [][]int32
	Codes     [][]bool
	Tree      []hsNode
}

func NewLossLayer(lossType LossName, wo Matrix, targetCounts []int64, neg int32, seed int64) *LossLayer {
	l := &LossLayer{
		Type: lossType,
		WO:   wo,
	}
	switch lossType {
	case LossNS:
		l.initNegativeSampling(targetCounts, seed)
	case LossHS:
		l.buildHuffmanTree(targetCounts)
	}
	return l
}

func (l *LossLayer) initNegativeSampling(counts []int64, seed int64) {
	if len(counts) == 0 {
		return
	}
	var z float64
	for _, c := range counts {
		z += math.Pow(float64(c), 0.5)
	}
	tableSize := negTableSize
	if len(counts)*1000 < tableSize {
		tableSize = len(counts) * 1000
		if tableSize < 10000 {
			tableSize = 10000
		}
	}
	var negs []int32
	for i, c := range counts {
		cnt := int(math.Pow(float64(c), 0.5) * float64(tableSize) / z)
		if cnt < 1 {
			cnt = 1
		}
		for j := 0; j < cnt; j++ {
			negs = append(negs, int32(i))
		}
	}
	rng := rand.New(rand.NewSource(seed))
	rng.Shuffle(len(negs), func(i, j int) { negs[i], negs[j] = negs[j], negs[i] })
	l.Negatives = negs
}

func (l *LossLayer) buildHuffmanTree(counts []int64) {
	osz := int32(len(counts))
	if osz == 0 {
		return
	}
	if osz == 1 {
		l.Tree = make([]hsNode, 1)
		l.Paths = [][]int32{{}}
		l.Codes = [][]bool{{}}
		return
	}
	l.Tree = make([]hsNode, 2*osz-1)
	for i := int32(0); i < 2*osz-1; i++ {
		l.Tree[i].parent = -1
		l.Tree[i].left = -1
		l.Tree[i].right = -1
		l.Tree[i].count = 1e15
	}
	for i := int32(0); i < osz; i++ {
		l.Tree[i].count = counts[i]
	}
	leaf := osz - 1
	node := osz
	for i := osz; i < 2*osz-1; i++ {
		var mini [2]int32
		for j := 0; j < 2; j++ {
			if leaf >= 0 && l.Tree[leaf].count < l.Tree[node].count {
				mini[j] = leaf
				leaf--
			} else {
				mini[j] = node
				node++
			}
		}
		l.Tree[i].left = mini[0]
		l.Tree[i].right = mini[1]
		l.Tree[i].count = l.Tree[mini[0]].count + l.Tree[mini[1]].count
		l.Tree[mini[0]].parent = i
		l.Tree[mini[1]].parent = i
		l.Tree[mini[1]].binary = true
	}

	l.Paths = make([][]int32, osz)
	l.Codes = make([][]bool, osz)
	for i := int32(0); i < osz; i++ {
		var path []int32
		var code []bool
		j := i
		for l.Tree[j].parent != -1 {
			path = append(path, l.Tree[j].parent-osz)
			code = append(code, l.Tree[j].binary)
			j = l.Tree[j].parent
		}
		l.Paths[i] = path
		l.Codes[i] = code
	}
}

func (l *LossLayer) binaryLogistic(target int32, state *ModelState, labelIsTrue bool, lr float32, backprop bool) float32 {
	score := FastSigmoid(l.WO.DotRow(state.Hidden, int64(target)))
	var labelVal float32
	if labelIsTrue {
		labelVal = 1.0
	}
	if backprop {
		alpha := lr * (labelVal - score)
		l.WO.AddRowToVector(state.Grad, int64(target), alpha)
		l.WO.AddVectorToRow(state.Hidden, int64(target), alpha)
	}
	if labelIsTrue {
		return -FastLog(score)
	}
	return -FastLog(1.0 - score)
}

func (l *LossLayer) computeOutputSoftmax(state *ModelState) {
	osz := l.WO.Rows()
	if osz == 0 {
		return
	}
	maxVal := float32(-math.MaxFloat32)
	for i := int64(0); i < osz; i++ {
		s := l.WO.DotRow(state.Hidden, i)
		state.Output[i] = s
		if s > maxVal {
			maxVal = s
		}
	}
	var z float64
	for i := int64(0); i < osz; i++ {
		e := math.Exp(float64(state.Output[i] - maxVal))
		state.Output[i] = float32(e)
		z += e
	}
	invZ := float32(1.0 / z)
	for i := int64(0); i < osz; i++ {
		state.Output[i] *= invZ
	}
}

func (l *LossLayer) Forward(targets []int32, targetIndex int, state *ModelState, lr float32, backprop bool, negCount int32) float32 {
	if len(targets) == 0 {
		return 0
	}
	for i := range state.Grad {
		state.Grad[i] = 0
	}
	target := targets[targetIndex]

	switch l.Type {
	case LossSoftmax:
		l.computeOutputSoftmax(state)
		if backprop {
			osz := int32(l.WO.Rows())
			for i := int32(0); i < osz; i++ {
				var lbl float32
				if i == target {
					lbl = 1.0
				}
				alpha := lr * (lbl - state.Output[i])
				l.WO.AddRowToVector(state.Grad, int64(i), alpha)
				l.WO.AddVectorToRow(state.Hidden, int64(i), alpha)
			}
		}
		return -FastLog(state.Output[target])

	case LossNS:
		loss := l.binaryLogistic(target, state, true, lr, backprop)
		if len(l.Negatives) > 0 {
			osz := int32(l.WO.Rows())
			if osz > 1 {
				for n := int32(0); n < negCount; n++ {
					negTarget := l.Negatives[state.Rng.Intn(len(l.Negatives))]
					if negTarget == target {
						continue
					}
					loss += l.binaryLogistic(negTarget, state, false, lr, backprop)
				}
			}
		}
		return loss

	case LossHS:
		var loss float32
		path := l.Paths[target]
		code := l.Codes[target]
		for i := range path {
			loss += l.binaryLogistic(path[i], state, code[i], lr, backprop)
		}
		return loss

	case LossOVA:
		var loss float32
		targetSet := make(map[int32]bool, len(targets))
		for _, t := range targets {
			targetSet[t] = true
		}
		osz := int32(l.WO.Rows())
		for i := int32(0); i < osz; i++ {
			isPos := targetSet[i]
			loss += l.binaryLogistic(i, state, isPos, lr, backprop)
		}
		return loss
	}
	return 0
}

func (l *LossLayer) dfsHS(k int, threshold float32, node int32, score float32, state *ModelState, heap *[]Prediction) {
	if score < float32(math.Log(float64(threshold))) {
		return
	}
	if len(*heap) == k && score < (*heap)[k-1].Prob {
		return
	}
	osz := int32(len(l.Paths))
	if l.Tree[node].left == -1 && l.Tree[node].right == -1 {
		*heap = append(*heap, Prediction{Prob: score, Label: node})
		sort.Slice(*heap, func(i, j int) bool { return (*heap)[i].Prob > (*heap)[j].Prob })
		if len(*heap) > k {
			*heap = (*heap)[:k]
		}
		return
	}
	f := FastSigmoid(l.WO.DotRow(state.Hidden, int64(node-osz)))
	l.dfsHS(k, threshold, l.Tree[node].left, score+FastLog(1.0-f), state, heap)
	l.dfsHS(k, threshold, l.Tree[node].right, score+FastLog(f), state, heap)
}

func (l *LossLayer) Predict(k int, threshold float32, state *ModelState) []Prediction {
	if k <= 0 {
		k = 1
	}
	if l.Type == LossHS && len(l.Tree) > 1 {
		var heap []Prediction
		osz := int32(len(l.Paths))
		l.dfsHS(k, threshold, 2*osz-2, 0.0, state, &heap)
		for i := range heap {
			heap[i].Prob = float32(math.Exp(float64(heap[i].Prob)))
		}
		return heap
	}

	osz := int32(l.WO.Rows())
	if l.Type == LossSoftmax {
		l.computeOutputSoftmax(state)
	} else {
		// OVA or NS
		for i := int32(0); i < osz; i++ {
			state.Output[i] = FastSigmoid(l.WO.DotRow(state.Hidden, int64(i)))
		}
	}

	preds := make([]Prediction, 0, osz)
	for i := int32(0); i < osz; i++ {
		p := state.Output[i]
		if p >= threshold {
			preds = append(preds, Prediction{Prob: p, Label: i})
		}
	}
	sort.SliceStable(preds, func(i, j int) bool {
		return preds[i].Prob > preds[j].Prob
	})
	if len(preds) > k {
		preds = preds[:k]
	}
	return preds
}

type NNModel struct {
	WI   Matrix
	WO   Matrix
	Loss *LossLayer
	Norm bool // true for supervised, false for skipgram/cbow? Wait: CBOW & Sup both average hidden!
}

func ComputeHidden(wi Matrix, input []int32, hidden []float32) {
	for i := range hidden {
		hidden[i] = 0
	}
	if len(input) == 0 {
		return
	}
	for _, idx := range input {
		if idx >= 0 && int64(idx) < wi.Rows() {
			wi.AddRowToVector(hidden, int64(idx), 1.0)
		}
	}
	inv := 1.0 / float32(len(input))
	for i := range hidden {
		hidden[i] *= inv
	}
}

func UpdateModel(wi Matrix, loss *LossLayer, input []int32, targets []int32, targetIndex int, lr float32, neg int32, normGrad bool, state *ModelState) float32 {
	if len(input) == 0 || len(targets) == 0 {
		return 0
	}
	ComputeHidden(wi, input, state.Hidden)
	lossVal := loss.Forward(targets, targetIndex, state, lr, true, neg)
	if normGrad {
		inv := 1.0 / float32(len(input))
		for i := range state.Grad {
			state.Grad[i] *= inv
		}
	}
	for _, idx := range input {
		if idx >= 0 && int64(idx) < wi.Rows() {
			wi.AddVectorToRow(state.Grad, int64(idx), 1.0)
		}
	}
	return lossVal
}
