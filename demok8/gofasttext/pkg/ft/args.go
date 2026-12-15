package ft

import (
	"encoding/binary"
	"fmt"
	"io"
	"strconv"
	"strings"
)

const (
	FastTextMagic   int32 = 793712314
	FastTextVersion int32 = 12
)

type ModelName int32

const (
	ModelCBOW ModelName = 1
	ModelSG   ModelName = 2
	ModelSup  ModelName = 3
)

type LossName int32

const (
	LossHS      LossName = 1
	LossNS      LossName = 2
	LossSoftmax LossName = 3
	LossOVA     LossName = 4
)

type Args struct {
	Input              string
	Output             string
	LR                 float64
	LRUpdateRate       int32
	Dim                int32
	WS                 int32
	Epoch              int32
	MinCount           int32
	MinCountLabel      int32
	Neg                int32
	WordNgrams         int32
	Loss               LossName
	Model              ModelName
	Bucket             int32
	Minn               int32
	Maxn               int32
	Thread             int
	T                  float64
	Label              string
	Verbose            int
	PretrainedVectors  string
	SaveOutput         bool
	Seed               int64
	QOut               bool
	Retrain            bool
	QNorm              bool
	Cutoff             int
	DSub               int
	AutotuneValidation string
	AutotuneMetric     string
	AutotunePreds      int
	AutotuneDuration   int
	AutotuneModelSize  string
}

func NewDefaultArgs(model ModelName) *Args {
	a := &Args{
		LR:               0.05,
		LRUpdateRate:     100,
		Dim:              100,
		WS:               5,
		Epoch:            5,
		MinCount:         5,
		MinCountLabel:    0,
		Neg:              5,
		WordNgrams:       1,
		Loss:             LossNS,
		Model:            model,
		Bucket:           2000000,
		Minn:             3,
		Maxn:             6,
		Thread:           4,
		T:                1e-4,
		Label:            "__label__",
		Verbose:          2,
		Seed:             0,
		DSub:             2,
		AutotuneMetric:   "f1",
		AutotunePreds:    1,
		AutotuneDuration: 300,
	}
	if model == ModelSup {
		a.Loss = LossSoftmax
		a.MinCount = 1
		a.Minn = 0
		a.Maxn = 0
		a.LR = 0.1
	}
	return a
}

func ParseArgs(model ModelName, cliArgs []string) (*Args, error) {
	a := NewDefaultArgs(model)
	bucketExplicit := false
	for i := 0; i < len(cliArgs); i++ {
		arg := cliArgs[i]
		if arg == "-h" || arg == "--help" {
			return nil, fmt.Errorf("help requested")
		}
		needVal := func() (string, error) {
			if i+1 >= len(cliArgs) {
				return "", fmt.Errorf("missing value for argument %s", arg)
			}
			i++
			return cliArgs[i], nil
		}
		switch arg {
		case "-input":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			a.Input = v
		case "-output":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			a.Output = v
		case "-lr":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			f, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return nil, fmt.Errorf("invalid -lr %q: %w", v, err)
			}
			a.LR = f
		case "-lrUpdateRate":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.LRUpdateRate = int32(n)
		case "-dim":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.Dim = int32(n)
		case "-ws":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.WS = int32(n)
		case "-epoch":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.Epoch = int32(n)
		case "-minCount":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.MinCount = int32(n)
		case "-minCountLabel":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.MinCountLabel = int32(n)
		case "-neg":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.Neg = int32(n)
		case "-wordNgrams":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.WordNgrams = int32(n)
		case "-loss":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			switch strings.ToLower(v) {
			case "hs":
				a.Loss = LossHS
			case "ns":
				a.Loss = LossNS
			case "softmax":
				a.Loss = LossSoftmax
			case "ova", "one-vs-all":
				a.Loss = LossOVA
			default:
				return nil, fmt.Errorf("unknown loss: %s", v)
			}
		case "-bucket":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.Bucket = int32(n)
			bucketExplicit = true
		case "-minn":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.Minn = int32(n)
		case "-maxn":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.Maxn = int32(n)
		case "-thread":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			if n < 1 {
				n = 1
			}
			a.Thread = n
		case "-t":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			f, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return nil, err
			}
			a.T = f
		case "-label":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			a.Label = v
		case "-verbose":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.Verbose = n
		case "-pretrainedVectors":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			a.PretrainedVectors = v
		case "-saveOutput":
			a.SaveOutput = true
			if i+1 < len(cliArgs) && (cliArgs[i+1] == "0" || cliArgs[i+1] == "1" || cliArgs[i+1] == "true" || cliArgs[i+1] == "false") {
				i++
				a.SaveOutput = cliArgs[i] == "1" || cliArgs[i] == "true"
			}
		case "-seed":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.ParseInt(v, 10, 64)
			if err != nil {
				return nil, err
			}
			a.Seed = n
		case "-qout":
			a.QOut = true
		case "-retrain":
			a.Retrain = true
		case "-qnorm":
			a.QNorm = true
		case "-cutoff":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.Cutoff = n
		case "-dsub":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.DSub = n
		case "-autotune-validation":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			a.AutotuneValidation = v
		case "-autotune-metric":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			a.AutotuneMetric = v
		case "-autotune-predictions":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.AutotunePreds = n
		case "-autotune-duration":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return nil, err
			}
			a.AutotuneDuration = n
		case "-autotune-modelsize":
			v, err := needVal()
			if err != nil {
				return nil, err
			}
			a.AutotuneModelSize = v
		default:
			return nil, fmt.Errorf("unknown argument: %s", arg)
		}
	}

	if a.WordNgrams <= 1 && a.Maxn == 0 && !bucketExplicit {
		a.Bucket = 0
	}
	return a, nil
}

func (a *Args) Save(w io.Writer) error {
	fields := []int32{
		a.Dim, a.WS, a.Epoch, a.MinCount, a.Neg, a.WordNgrams,
		int32(a.Loss), int32(a.Model), a.Bucket, a.Minn, a.Maxn, a.LRUpdateRate,
	}
	for _, f := range fields {
		if err := binary.Write(w, binary.LittleEndian, f); err != nil {
			return err
		}
	}
	return binary.Write(w, binary.LittleEndian, a.T)
}

func (a *Args) Load(r io.Reader) error {
	var fields [12]int32
	if err := binary.Read(r, binary.LittleEndian, &fields); err != nil {
		return err
	}
	a.Dim = fields[0]
	a.WS = fields[1]
	a.Epoch = fields[2]
	a.MinCount = fields[3]
	a.Neg = fields[4]
	a.WordNgrams = fields[5]
	a.Loss = LossName(fields[6])
	a.Model = ModelName(fields[7])
	a.Bucket = fields[8]
	a.Minn = fields[9]
	a.Maxn = fields[10]
	a.LRUpdateRate = fields[11]
	if err := binary.Read(r, binary.LittleEndian, &a.T); err != nil {
		return err
	}
	if a.Label == "" {
		a.Label = "__label__"
	}
	return nil
}
