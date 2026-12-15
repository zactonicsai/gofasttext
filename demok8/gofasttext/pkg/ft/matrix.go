package ft

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand"
	"sort"
)

type Matrix interface {
	Rows() int64
	Cols() int64
	DotRow(vec []float32, i int64) float32
	AddVectorToRow(vec []float32, i int64, a float32)
	AddRowToVector(vec []float32, i int64, a float32)
	L2NormRow(i int64) float32
	Save(w io.Writer) error
}

type DenseMatrix struct {
	M    int64
	N    int64
	Data []float32
}

func NewDenseMatrix(m, n int64) *DenseMatrix {
	return &DenseMatrix{
		M:    m,
		N:    n,
		Data: make([]float32, m*n),
	}
}

func (dm *DenseMatrix) Rows() int64 { return dm.M }
func (dm *DenseMatrix) Cols() int64 { return dm.N }

func (dm *DenseMatrix) Uniform(a float32, seed int64) {
	rng := rand.New(rand.NewSource(seed))
	for i := range dm.Data {
		dm.Data[i] = (rng.Float32()*2 - 1) * a
	}
}

func (dm *DenseMatrix) Zero() {
	for i := range dm.Data {
		dm.Data[i] = 0
	}
}

func (dm *DenseMatrix) RowSlice(i int64) []float32 {
	off := i * dm.N
	return dm.Data[off : off+dm.N]
}

func (dm *DenseMatrix) DotRow(vec []float32, i int64) float32 {
	row := dm.Data[i*dm.N : (i+1)*dm.N]
	var d float32
	for j := int64(0); j < dm.N; j++ {
		d += row[j] * vec[j]
	}
	return d
}

func (dm *DenseMatrix) AddVectorToRow(vec []float32, i int64, a float32) {
	row := dm.Data[i*dm.N : (i+1)*dm.N]
	for j := int64(0); j < dm.N; j++ {
		row[j] += a * vec[j]
	}
}

func (dm *DenseMatrix) AddRowToVector(vec []float32, i int64, a float32) {
	row := dm.Data[i*dm.N : (i+1)*dm.N]
	if a == 1.0 {
		for j := int64(0); j < dm.N; j++ {
			vec[j] += row[j]
		}
		return
	}
	for j := int64(0); j < dm.N; j++ {
		vec[j] += a * row[j]
	}
}

func (dm *DenseMatrix) L2NormRow(i int64) float32 {
	row := dm.Data[i*dm.N : (i+1)*dm.N]
	var sum float64
	for _, v := range row {
		sum += float64(v) * float64(v)
	}
	return float32(math.Sqrt(sum))
}

func (dm *DenseMatrix) SelectRows(rows []int32) *DenseMatrix {
	res := NewDenseMatrix(int64(len(rows)), dm.N)
	for outIdx, srcIdx := range rows {
		copy(res.RowSlice(int64(outIdx)), dm.RowSlice(int64(srcIdx)))
	}
	return res
}

func (dm *DenseMatrix) Save(w io.Writer) error {
	if err := binary.Write(w, binary.LittleEndian, dm.M); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, dm.N); err != nil {
		return err
	}
	buf := make([]byte, 4*int(dm.N))
	for r := int64(0); r < dm.M; r++ {
		row := dm.Data[r*dm.N : (r+1)*dm.N]
		for c, v := range row {
			binary.LittleEndian.PutUint32(buf[c*4:(c+1)*4], math.Float32bits(v))
		}
		if _, err := w.Write(buf); err != nil {
			return err
		}
	}
	return nil
}

func LoadDenseMatrix(r io.Reader) (*DenseMatrix, error) {
	var m, n int64
	if err := binary.Read(r, binary.LittleEndian, &m); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return nil, err
	}
	dm := NewDenseMatrix(m, n)
	buf := make([]byte, 4*int(n))
	for rowIdx := int64(0); rowIdx < m; rowIdx++ {
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, err
		}
		row := dm.Data[rowIdx*n : (rowIdx+1)*n]
		for c := int64(0); c < n; c++ {
			row[c] = math.Float32frombits(binary.LittleEndian.Uint32(buf[c*4 : (c+1)*4]))
		}
	}
	return dm, nil
}

// ProductQuantizer implements C++ fastText ProductQuantizer (ksub=256, nbits=8).
const (
	pqNBits = 8
	pqKSub  = 1 << pqNBits // 256
)

type ProductQuantizer struct {
	Dim       int32
	NSubQ     int32
	DSub      int32
	LastDSub  int32
	Centroids []float32
}

func NewProductQuantizer(dim, dsub int32) *ProductQuantizer {
	if dsub < 1 {
		dsub = 2
	}
	if dsub > dim {
		dsub = dim
	}
	nsubq := dim / dsub
	lastdsub := dim % dsub
	if lastdsub == 0 {
		lastdsub = dsub
	} else {
		nsubq++
	}
	return &ProductQuantizer{
		Dim:       dim,
		NSubQ:     nsubq,
		DSub:      dsub,
		LastDSub:  lastdsub,
		Centroids: make([]float32, int(dim)*pqKSub),
	}
}

func (pq *ProductQuantizer) getCentroidOffset(m int32, i uint8) int {
	if m == pq.NSubQ-1 {
		return int(m*pqKSub*pq.DSub) + int(i)*int(pq.LastDSub)
	}
	return int((m*pqKSub + int32(i)) * pq.DSub)
}

func (pq *ProductQuantizer) subDim(m int32) int {
	if m == pq.NSubQ-1 {
		return int(pq.LastDSub)
	}
	return int(pq.DSub)
}

func distL2(x, y []float32) float32 {
	var d float32
	for i := range x {
		diff := x[i] - y[i]
		d += diff * diff
	}
	return d
}

func (pq *ProductQuantizer) assignCentroid(x []float32, m int32) uint8 {
	d := pq.subDim(m)
	bestK := uint8(0)
	off0 := pq.getCentroidOffset(m, 0)
	bestDist := distL2(x, pq.Centroids[off0:off0+d])
	for k := 1; k < pqKSub; k++ {
		off := pq.getCentroidOffset(m, uint8(k))
		dist := distL2(x, pq.Centroids[off:off+d])
		if dist < bestDist {
			bestDist = dist
			bestK = uint8(k)
		}
	}
	return bestK
}

func (pq *ProductQuantizer) Train(n int, x []float32, seed int64) {
	if n == 0 {
		return
	}
	rng := rand.New(rand.NewSource(seed))
	maxPoints := 256 * pqKSub
	np := n
	if np > maxPoints {
		np = maxPoints
	}
	perm := make([]int, n)
	for i := range perm {
		perm[i] = i
	}

	for m := int32(0); m < pq.NSubQ; m++ {
		d := pq.subDim(m)
		rng.Shuffle(len(perm), func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })

		subData := make([]float32, np*d)
		colStart := int(m * pq.DSub)
		for i := 0; i < np; i++ {
			src := x[perm[i]*int(pq.Dim)+colStart : perm[i]*int(pq.Dim)+colStart+d]
			copy(subData[i*d:(i+1)*d], src)
		}

		// Initialize centroids from sample points
		for k := 0; k < pqKSub; k++ {
			off := pq.getCentroidOffset(m, uint8(k))
			srcIdx := k % np
			copy(pq.Centroids[off:off+d], subData[srcIdx*d:(srcIdx+1)*d])
		}

		// Run 15 k-means iterations
		counts := make([]int, pqKSub)
		sums := make([]float32, pqKSub*d)
		for iter := 0; iter < 15; iter++ {
			for k := range counts {
				counts[k] = 0
			}
			for j := range sums {
				sums[j] = 0
			}
			for i := 0; i < np; i++ {
				pt := subData[i*d : (i+1)*d]
				c := int(pq.assignCentroid(pt, m))
				counts[c]++
				for j := 0; j < d; j++ {
					sums[c*d+j] += pt[j]
				}
			}
			for k := 0; k < pqKSub; k++ {
				off := pq.getCentroidOffset(m, uint8(k))
				if counts[k] > 0 {
					inv := 1.0 / float32(counts[k])
					for j := 0; j < d; j++ {
						pq.Centroids[off+j] = sums[k*d+j] * inv
					}
				} else {
					rIdx := rng.Intn(np)
					copy(pq.Centroids[off:off+d], subData[rIdx*d:(rIdx+1)*d])
				}
			}
		}
	}
}

func (pq *ProductQuantizer) ComputeCodes(x []float32, codes []uint8, n int) {
	for i := 0; i < n; i++ {
		row := x[i*int(pq.Dim) : (i+1)*int(pq.Dim)]
		for m := int32(0); m < pq.NSubQ; m++ {
			d := pq.subDim(m)
			colStart := int(m * pq.DSub)
			codes[i*int(pq.NSubQ)+int(m)] = pq.assignCentroid(row[colStart:colStart+d], m)
		}
	}
}

func (pq *ProductQuantizer) AddCode(vec []float32, codes []uint8, t int64, alpha float32) {
	codeBase := t * int64(pq.NSubQ)
	for m := int32(0); m < pq.NSubQ; m++ {
		d := pq.subDim(m)
		cOff := pq.getCentroidOffset(m, codes[codeBase+int64(m)])
		colStart := int(m * pq.DSub)
		for j := 0; j < d; j++ {
			vec[colStart+j] += alpha * pq.Centroids[cOff+j]
		}
	}
}

func (pq *ProductQuantizer) MulCode(vec []float32, codes []uint8, t int64, alpha float32) float32 {
	var res float32
	codeBase := t * int64(pq.NSubQ)
	for m := int32(0); m < pq.NSubQ; m++ {
		d := pq.subDim(m)
		cOff := pq.getCentroidOffset(m, codes[codeBase+int64(m)])
		colStart := int(m * pq.DSub)
		for j := 0; j < d; j++ {
			res += vec[colStart+j] * pq.Centroids[cOff+j]
		}
	}
	return res * alpha
}

func (pq *ProductQuantizer) Save(w io.Writer) error {
	if err := binary.Write(w, binary.LittleEndian, pq.Dim); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, pq.NSubQ); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, pq.DSub); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, pq.LastDSub); err != nil {
		return err
	}
	return binary.Write(w, binary.LittleEndian, pq.Centroids)
}

func LoadProductQuantizer(r io.Reader) (*ProductQuantizer, error) {
	pq := &ProductQuantizer{}
	if err := binary.Read(r, binary.LittleEndian, &pq.Dim); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &pq.NSubQ); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &pq.DSub); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &pq.LastDSub); err != nil {
		return nil, err
	}
	pq.Centroids = make([]float32, int(pq.Dim)*pqKSub)
	if err := binary.Read(r, binary.LittleEndian, pq.Centroids); err != nil {
		return nil, err
	}
	return pq, nil
}

type QuantMatrix struct {
	QNorm     bool
	M         int64
	N         int64
	CodeSize  int32
	Codes     []uint8
	PQ        *ProductQuantizer
	NormCodes []uint8
	NPQ       *ProductQuantizer
}

func NewQuantMatrix(mat *DenseMatrix, dsub int, qnorm bool, seed int64) *QuantMatrix {
	qm := &QuantMatrix{
		QNorm:    qnorm,
		M:        mat.M,
		N:        mat.N,
		PQ:       NewProductQuantizer(int32(mat.N), int32(dsub)),
	}
	qm.CodeSize = int32(qm.M) * qm.PQ.NSubQ
	qm.Codes = make([]uint8, qm.CodeSize)

	workData := make([]float32, len(mat.Data))
	copy(workData, mat.Data)

	if qnorm {
		norms := make([]float32, mat.M)
		for i := int64(0); i < mat.M; i++ {
			norm := mat.L2NormRow(i)
			norms[i] = norm
			if norm > 1e-8 {
				row := workData[i*mat.N : (i+1)*mat.N]
				inv := 1.0 / norm
				for j := range row {
					row[j] *= inv
				}
			}
		}
		qm.NPQ = NewProductQuantizer(1, 1)
		qm.NPQ.Train(int(mat.M), norms, seed+1)
		qm.NormCodes = make([]uint8, mat.M)
		qm.NPQ.ComputeCodes(norms, qm.NormCodes, int(mat.M))
	}

	qm.PQ.Train(int(mat.M), workData, seed)
	qm.PQ.ComputeCodes(workData, qm.Codes, int(mat.M))
	return qm
}

func (qm *QuantMatrix) Rows() int64 { return qm.M }
func (qm *QuantMatrix) Cols() int64 { return qm.N }

func (qm *QuantMatrix) normFactor(i int64) float32 {
	if !qm.QNorm || qm.NPQ == nil {
		return 1.0
	}
	off := qm.NPQ.getCentroidOffset(0, qm.NormCodes[i])
	return qm.NPQ.Centroids[off]
}

func (qm *QuantMatrix) DotRow(vec []float32, i int64) float32 {
	return qm.PQ.MulCode(vec, qm.Codes, i, qm.normFactor(i))
}

func (qm *QuantMatrix) AddVectorToRow(_ []float32, _ int64, _ float32) {
	// QuantMatrix is read-only after quantization
}

func (qm *QuantMatrix) AddRowToVector(vec []float32, i int64, a float32) {
	qm.PQ.AddCode(vec, qm.Codes, i, a*qm.normFactor(i))
}

func (qm *QuantMatrix) L2NormRow(i int64) float32 {
	tmp := make([]float32, qm.N)
	qm.AddRowToVector(tmp, i, 1.0)
	var sum float64
	for _, v := range tmp {
		sum += float64(v) * float64(v)
	}
	return float32(math.Sqrt(sum))
}

func (qm *QuantMatrix) Save(w io.Writer) error {
	var qn uint8
	if qm.QNorm {
		qn = 1
	}
	if err := binary.Write(w, binary.LittleEndian, qn); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, qm.M); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, qm.N); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, qm.CodeSize); err != nil {
		return err
	}
	if _, err := w.Write(qm.Codes); err != nil {
		return err
	}
	if err := qm.PQ.Save(w); err != nil {
		return err
	}
	if qm.QNorm {
		if _, err := w.Write(qm.NormCodes); err != nil {
			return err
		}
		if err := qm.NPQ.Save(w); err != nil {
			return err
		}
	}
	return nil
}

func LoadQuantMatrix(r io.Reader) (*QuantMatrix, error) {
	qm := &QuantMatrix{}
	var qn uint8
	if err := binary.Read(r, binary.LittleEndian, &qn); err != nil {
		return nil, err
	}
	qm.QNorm = qn != 0
	if err := binary.Read(r, binary.LittleEndian, &qm.M); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &qm.N); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &qm.CodeSize); err != nil {
		return nil, err
	}
	qm.Codes = make([]uint8, qm.CodeSize)
	if _, err := io.ReadFull(r, qm.Codes); err != nil {
		return nil, err
	}
	pq, err := LoadProductQuantizer(r)
	if err != nil {
		return nil, err
	}
	qm.PQ = pq
	if qm.QNorm {
		qm.NormCodes = make([]uint8, qm.M)
		if _, err := io.ReadFull(r, qm.NormCodes); err != nil {
			return nil, err
		}
		npq, err := LoadProductQuantizer(r)
		if err != nil {
			return nil, err
		}
		qm.NPQ = npq
	}
	return qm, nil
}

// SelectTopRowsByNorm selects top cutoff word rows + ngram rows by L2 norm for quantization pruning.
func SelectTopRowsByNorm(dm *DenseMatrix, nwords int32, cutoff int) []int32 {
	if cutoff <= 0 || int64(cutoff) >= dm.M {
		all := make([]int32, dm.M)
		for i := range all {
			all[i] = int32(i)
		}
		return all
	}
	type rowNorm struct {
		idx  int32
		norm float32
	}
	norms := make([]rowNorm, 0, dm.M)
	// Always keep EOS (index 0 if present)
	for i := int32(0); i < int32(dm.M); i++ {
		n := dm.L2NormRow(int64(i))
		if i == 0 {
			n = float32(math.MaxFloat32)
		}
		norms = append(norms, rowNorm{idx: i, norm: n})
	}
	sort.Slice(norms, func(i, j int) bool {
		return norms[i].norm > norms[j].norm
	})
	if cutoff > len(norms) {
		cutoff = len(norms)
	}
	res := make([]int32, cutoff)
	for i := 0; i < cutoff; i++ {
		res[i] = norms[i].idx
	}
	// Put word indices first in ascending order, then ngram indices
	sort.Slice(res, func(i, j int) bool {
		wi := res[i] < nwords
		wj := res[j] < nwords
		if wi != wj {
			return wi
		}
		return res[i] < res[j]
	})
	return res
}

func DumpMatrixSummary(m Matrix) string {
	return fmt.Sprintf("%d %d", m.Rows(), m.Cols())
}
