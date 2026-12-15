package ft

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand"
	"sort"
	"strings"
)

const (
	EOS = "</s>"
	BOW = "<"
	EOW = ">"

	MaxVocabSize = 30000000
	MaxLineSize  = 1024
)

type EntryType int8

const (
	EntryWord  EntryType = 0
	EntryLabel EntryType = 1
)

type Entry struct {
	Word     string
	Count    int64
	Type     EntryType
	Subwords []int32
}

type Dictionary struct {
	Args         *Args
	Words        []Entry
	Word2Int     map[string]int32
	Size         int32
	NWords       int32
	NLabels      int32
	NTokens      int64
	PruneIdxSize int64
	PruneIdx     map[int32]int32
	Piscard      []float32
}

func NewDictionary(args *Args) *Dictionary {
	return &Dictionary{
		Args:         args,
		Word2Int:     make(map[string]int32),
		PruneIdxSize: -1,
		PruneIdx:     make(map[int32]int32),
	}
}

// Hash implements exact C++ fastText FNV-1a over signed int8 bytes.
func Hash(s string) uint32 {
	h := uint32(2166136261)
	for i := 0; i < len(s); i++ {
		sb := int8(s[i])
		h ^= uint32(int32(sb))
		h *= 16777619
	}
	return h
}

func (d *Dictionary) GetType(w string) EntryType {
	if strings.HasPrefix(w, d.Args.Label) {
		return EntryLabel
	}
	return EntryWord
}

func (d *Dictionary) Add(w string) {
	d.NTokens++
	if idx, ok := d.Word2Int[w]; ok {
		d.Words[idx].Count++
		return
	}
	idx := int32(len(d.Words))
	d.Words = append(d.Words, Entry{
		Word:  w,
		Count: 1,
		Type:  d.GetType(w),
	})
	d.Word2Int[w] = idx
	d.Size++
}

// ReadWord reads one token matching C++ fastText Dictionary::readWord.
func ReadWord(r *bufio.Reader) (string, error) {
	var buf []byte
	for {
		b, err := r.ReadByte()
		if err != nil {
			if err == io.EOF {
				if len(buf) > 0 {
					return string(buf), nil
				}
				return "", io.EOF
			}
			return "", err
		}
		if b == '\r' {
			continue
		}
		if b == ' ' || b == '\n' || b == '\t' || b == '\v' || b == '\f' || b == 0 {
			if len(buf) == 0 {
				if b == '\n' {
					return EOS, nil
				}
				continue
			}
			if b == '\n' {
				_ = r.UnreadByte()
			}
			return string(buf), nil
		}
		buf = append(buf, b)
	}
}

func (d *Dictionary) ReadFromFile(r io.Reader) error {
	br := bufio.NewReaderSize(r, 64*1024)
	minThreshold := int64(1)
	for {
		w, err := ReadWord(br)
		if err != nil {
			if err == io.EOF {
				break
			}
			return err
		}
		d.Add(w)
		if d.Size > int32(0.75*float64(MaxVocabSize)) {
			minThreshold++
			d.Threshold(minThreshold, minThreshold)
		}
	}
	d.Threshold(int64(d.Args.MinCount), int64(d.Args.MinCountLabel))
	d.InitTableDiscard()
	d.InitNgrams()
	return nil
}

func (d *Dictionary) Threshold(t, tl int64) {
	// Ensure EOS exists if any lines were read and model is supervised/unsupervised
	sort.SliceStable(d.Words, func(i, j int) bool {
		if d.Words[i].Type != d.Words[j].Type {
			return d.Words[i].Type < d.Words[j].Type
		}
		return d.Words[i].Count > d.Words[j].Count
	})

	kept := make([]Entry, 0, len(d.Words))
	for _, e := range d.Words {
		if e.Word == EOS && e.Type == EntryWord {
			kept = append(kept, e)
			continue
		}
		if (e.Type == EntryWord && e.Count < t) || (e.Type == EntryLabel && e.Count < tl) {
			continue
		}
		kept = append(kept, e)
	}

	d.Words = kept
	d.Size = 0
	d.NWords = 0
	d.NLabels = 0
	d.Word2Int = make(map[string]int32, len(kept))
	for i := range d.Words {
		d.Words[i].Subwords = nil
		d.Word2Int[d.Words[i].Word] = int32(i)
		d.Size++
		if d.Words[i].Type == EntryWord {
			d.NWords++
		} else {
			d.NLabels++
		}
	}
}

func (d *Dictionary) InitTableDiscard() {
	d.Piscard = make([]float32, d.Size)
	if d.NTokens == 0 {
		return
	}
	t := d.Args.T
	for i := int32(0); i < d.Size; i++ {
		f := float64(d.Words[i].Count) / float64(d.NTokens)
		if f > 0 {
			d.Piscard[i] = float32(math.Sqrt(t/f) + t/f)
		}
	}
}

func (d *Dictionary) Discard(id int32, randVal float32) bool {
	if d.Args.Model == ModelSup {
		return false
	}
	if id < 0 || id >= d.NWords {
		return false
	}
	return randVal > d.Piscard[id]
}

func (d *Dictionary) pushHash(ngrams *[]int32, id int32) {
	if d.PruneIdxSize == 0 || id < 0 {
		return
	}
	if d.PruneIdxSize > 0 {
		mapped, ok := d.PruneIdx[id]
		if !ok {
			return
		}
		id = mapped
	}
	*ngrams = append(*ngrams, d.NWords+id)
}

// ComputeSubwords computes character subwords matching C++ fastText UTF-8 character iteration.
func (d *Dictionary) ComputeSubwords(word string) ([]int32, []string) {
	var ngrams []int32
	var substrings []string
	if d.Args.Maxn <= 0 || d.Args.Bucket <= 0 {
		return ngrams, substrings
	}
	for i := 0; i < len(word); i++ {
		if (word[i] & 0xC0) == 0x80 {
			continue
		}
		var sb strings.Builder
		for j, n := i, int32(1); j < len(word) && n <= d.Args.Maxn; n++ {
			sb.WriteByte(word[j])
			j++
			for j < len(word) && (word[j]&0xC0) == 0x80 {
				sb.WriteByte(word[j])
				j++
			}
			if n >= d.Args.Minn && !(n == 1 && (i == 0 || j == len(word))) {
				ng := sb.String()
				h := int32(Hash(ng) % uint32(d.Args.Bucket))
				prevLen := len(ngrams)
				d.pushHash(&ngrams, h)
				if len(ngrams) > prevLen {
					substrings = append(substrings, ng)
				}
			}
		}
	}
	return ngrams, substrings
}

func (d *Dictionary) InitNgrams() {
	for i := int32(0); i < d.Size; i++ {
		d.Words[i].Subwords = []int32{i}
		if d.Words[i].Word != EOS && d.Words[i].Type == EntryWord {
			subs, _ := d.ComputeSubwords(BOW + d.Words[i].Word + EOW)
			d.Words[i].Subwords = append(d.Words[i].Subwords, subs...)
		}
	}
}

func (d *Dictionary) GetId(w string) int32 {
	if id, ok := d.Word2Int[w]; ok {
		return id
	}
	return -1
}

func (d *Dictionary) GetSubwordsForWord(w string) ([]int32, []string) {
	id := d.GetId(w)
	if w == EOS {
		if id >= 0 {
			return []int32{id}, []string{EOS}
		}
		return nil, nil
	}
	subs, strs := d.ComputeSubwords(BOW + w + EOW)
	if id >= 0 && d.Words[id].Type == EntryWord {
		allIds := append([]int32{id}, subs...)
		allStrs := append([]string{w}, strs...)
		return allIds, allStrs
	}
	return subs, strs
}

func (d *Dictionary) addSubwords(line *[]int32, token string, wid int32) {
	if wid < 0 {
		if token != EOS {
			subs, _ := d.ComputeSubwords(BOW + token + EOW)
			*line = append(*line, subs...)
		}
	} else {
		if d.Args.Maxn <= 0 {
			*line = append(*line, wid)
		} else {
			*line = append(*line, d.Words[wid].Subwords...)
		}
	}
}

func (d *Dictionary) AddWordNgrams(line *[]int32, hashes []int32, n int32) {
	if n <= 1 || d.Args.Bucket <= 0 {
		return
	}
	for i := 0; i < len(hashes); i++ {
		h := uint64(int64(hashes[i]))
		for j := i + 1; j < len(hashes) && int32(j-i) < n; j++ {
			h = h*116049371 + uint64(int64(hashes[j]))
			d.pushHash(line, int32(h%uint64(d.Args.Bucket)))
		}
	}
}

// GetLine parses one line from reader into words (including subwords & wordNgrams in sup mode) and labels.
func (d *Dictionary) GetLine(br *bufio.Reader, rng *rand.Rand) (words []int32, labels []int32, ntokens int32, err error) {
	if d.Args.Model == ModelSup {
		return d.getLineSupervised(br)
	}
	return d.getLineUnsupervised(br, rng)
}

func (d *Dictionary) getLineSupervised(br *bufio.Reader) ([]int32, []int32, int32, error) {
	var words []int32
	var labels []int32
	var wordHashes []int32
	var ntokens int32

	for {
		token, err := ReadWord(br)
		if err != nil {
			if err == io.EOF {
				if ntokens == 0 {
					return nil, nil, 0, io.EOF
				}
				break
			}
			return nil, nil, 0, err
		}
		ntokens++
		h := Hash(token)
		wid := d.GetId(token)
		etype := d.GetType(token)
		if wid >= 0 {
			etype = d.Words[wid].Type
		}
		if etype == EntryWord {
			d.addSubwords(&words, token, wid)
			wordHashes = append(wordHashes, int32(h))
		} else if etype == EntryLabel && wid >= 0 {
			labels = append(labels, wid-d.NWords)
		}
		if token == EOS {
			break
		}
	}
	d.AddWordNgrams(&words, wordHashes, d.Args.WordNgrams)
	return words, labels, ntokens, nil
}

// ParseTextFeatures converts an arbitrary query text string into supervised input indices & labels.
func (d *Dictionary) ParseTextFeatures(text string) (words []int32, labels []int32) {
	if !strings.HasSuffix(text, "\n") {
		text += "\n"
	}
	br := bufio.NewReader(strings.NewReader(text))
	w, l, _, _ := d.getLineSupervised(br)
	return w, l
}

func (d *Dictionary) getLineUnsupervised(br *bufio.Reader, rng *rand.Rand) ([]int32, []int32, int32, error) {
	var words []int32
	var ntokens int32
	for {
		token, err := ReadWord(br)
		if err != nil {
			if err == io.EOF {
				if ntokens == 0 {
					return nil, nil, 0, io.EOF
				}
				break
			}
			return nil, nil, 0, err
		}
		if token == EOS {
			break
		}
		ntokens++
		wid := d.GetId(token)
		if wid < 0 || d.Words[wid].Type != EntryWord {
			continue
		}
		if rng != nil && d.Discard(wid, rng.Float32()) {
			continue
		}
		words = append(words, wid)
		if len(words) > MaxLineSize {
			break
		}
	}
	return words, nil, ntokens, nil
}

func (d *Dictionary) GetCounts(etype EntryType) []int64 {
	var counts []int64
	for _, e := range d.Words {
		if e.Type == etype {
			counts = append(counts, e.Count)
		}
	}
	return counts
}

func (d *Dictionary) GetLabel(lid int32) (string, error) {
	if lid < 0 || lid >= d.NLabels {
		return "", fmt.Errorf("label id %d out of range [0, %d)", lid, d.NLabels)
	}
	return d.Words[d.NWords+lid].Word, nil
}

func (d *Dictionary) GetWord(wid int32) (string, error) {
	if wid < 0 || wid >= d.NWords {
		return "", fmt.Errorf("word id %d out of range [0, %d)", wid, d.NWords)
	}
	return d.Words[wid].Word, nil
}

func (d *Dictionary) Prune(idx []int32) {
	var words, ngrams []int32
	for _, id := range idx {
		if id < d.NWords {
			words = append(words, id)
		} else {
			ngrams = append(ngrams, id)
		}
	}
	sort.Slice(words, func(i, j int) bool { return words[i] < words[j] })

	var newWords []Entry
	j := 0
	for i := int32(0); i < int32(len(d.Words)); i++ {
		if d.Words[i].Type == EntryLabel || (j < len(words) && words[j] == i) {
			newWords = append(newWords, d.Words[i])
			if j < len(words) && words[j] == i {
				j++
			}
		}
	}

	d.PruneIdx = make(map[int32]int32, len(ngrams))
	for k, ng := range ngrams {
		d.PruneIdx[ng-d.NWords] = int32(k)
	}
	d.PruneIdxSize = int64(len(d.PruneIdx))

	d.Words = newWords
	d.Word2Int = make(map[string]int32, len(newWords))
	d.Size = 0
	d.NWords = 0
	d.NLabels = 0
	for i := range d.Words {
		d.Words[i].Subwords = nil
		d.Word2Int[d.Words[i].Word] = int32(i)
		d.Size++
		if d.Words[i].Type == EntryWord {
			d.NWords++
		} else {
			d.NLabels++
		}
	}
	d.InitNgrams()
}

func (d *Dictionary) Save(w io.Writer) error {
	if err := binary.Write(w, binary.LittleEndian, d.Size); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, d.NWords); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, d.NLabels); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, d.NTokens); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, d.PruneIdxSize); err != nil {
		return err
	}
	for _, e := range d.Words {
		if _, err := w.Write(append([]byte(e.Word), 0)); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, e.Count); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, int8(e.Type)); err != nil {
			return err
		}
	}
	// Deterministic ordering of pruneIdx
	if d.PruneIdxSize > 0 {
		keys := make([]int32, 0, len(d.PruneIdx))
		for k := range d.PruneIdx {
			keys = append(keys, k)
		}
		sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
		for _, first := range keys {
			second := d.PruneIdx[first]
			if err := binary.Write(w, binary.LittleEndian, first); err != nil {
				return err
			}
			if err := binary.Write(w, binary.LittleEndian, second); err != nil {
				return err
			}
		}
	}
	return nil
}

func (d *Dictionary) Load(r io.Reader) error {
	br, ok := r.(*bufio.Reader)
	if !ok {
		br = bufio.NewReader(r)
	}
	return d.LoadBuffered(br)
}

func (d *Dictionary) LoadBuffered(br *bufio.Reader) error {
	if err := binary.Read(br, binary.LittleEndian, &d.Size); err != nil {
		return err
	}
	if err := binary.Read(br, binary.LittleEndian, &d.NWords); err != nil {
		return err
	}
	if err := binary.Read(br, binary.LittleEndian, &d.NLabels); err != nil {
		return err
	}
	if err := binary.Read(br, binary.LittleEndian, &d.NTokens); err != nil {
		return err
	}
	if err := binary.Read(br, binary.LittleEndian, &d.PruneIdxSize); err != nil {
		return err
	}

	d.Words = make([]Entry, d.Size)
	d.Word2Int = make(map[string]int32, d.Size)
	for i := int32(0); i < d.Size; i++ {
		raw, err := br.ReadBytes(0)
		if err != nil {
			return err
		}
		word := string(raw[:len(raw)-1])
		var count int64
		var etype int8
		if err := binary.Read(br, binary.LittleEndian, &count); err != nil {
			return err
		}
		if err := binary.Read(br, binary.LittleEndian, &etype); err != nil {
			return err
		}
		d.Words[i] = Entry{
			Word:  word,
			Count: count,
			Type:  EntryType(etype),
		}
		d.Word2Int[word] = i
	}

	d.PruneIdx = make(map[int32]int32)
	for i := int64(0); i < d.PruneIdxSize; i++ {
		var first, second int32
		if err := binary.Read(br, binary.LittleEndian, &first); err != nil {
			return err
		}
		if err := binary.Read(br, binary.LittleEndian, &second); err != nil {
			return err
		}
		d.PruneIdx[first] = second
	}

	d.InitTableDiscard()
	d.InitNgrams()
	return nil
}
