package imgembed

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"

	onnxruntime "github.com/yalue/onnxruntime_go"
)

// ImageEmbedder runs the SigLIP ONNX model in-process for image and text
// embedding. It holds two claude-mem: one for image encoding, one for text
// encoding. Both produce 768-dim vectors in the same embedding space,
// enabling cross-modal similarity search.
type ImageEmbedder struct {
	modelDir string
	onnxPath string

	imgSess *onnxruntime.DynamicAdvancedSession // image_embeds output
	txtSess *onnxruntime.DynamicAdvancedSession // text_embeds output
	tok     *Tokenizer
	mu      sync.Mutex // serializes inference calls (ORT claude-mem are not thread-safe)
}

// New loads the SigLIP ONNX model from modelDir and returns a ready embedder.
// modelDir must contain model.onnx and tokenizer.json.
func New(modelDir string) (*ImageEmbedder, error) {
	if err := initORT(); err != nil {
		return nil, err
	}

	onnxPath := filepath.Join(modelDir, "model.onnx")
	if _, err := os.Stat(onnxPath); err != nil {
		return nil, fmt.Errorf("SigLIP model not found at %s: %w", onnxPath, err)
	}

	// Load tokenizer.
	tok, err := LoadTokenizer(modelDir)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}

	opts, err := onnxruntime.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("session options: %w", err)
	}
	defer opts.Destroy()

	threads := numThreads()
	if err := opts.SetIntraOpNumThreads(threads); err != nil {
		return nil, fmt.Errorf("set threads: %w", err)
	}

	// Image session: outputs image_embeds.
	imgSess, err := onnxruntime.NewDynamicAdvancedSession(
		onnxPath,
		[]string{"pixel_values", "input_ids"},
		[]string{"image_embeds"},
		opts,
	)
	if err != nil {
		return nil, fmt.Errorf("SigLIP image session: %w", err)
	}

	// Text session: outputs text_embeds (same model, different output).
	txtSess, err := onnxruntime.NewDynamicAdvancedSession(
		onnxPath,
		[]string{"pixel_values", "input_ids"},
		[]string{"text_embeds"},
		opts,
	)
	if err != nil {
		imgSess.Destroy()
		return nil, fmt.Errorf("SigLIP text session: %w", err)
	}

	return &ImageEmbedder{
		modelDir: modelDir,
		onnxPath: onnxPath,
		imgSess:  imgSess,
		txtSess:  txtSess,
		tok:      tok,
	}, nil
}

// ortThreads is the ORT intra-op thread count (2 default — images are heavier
// than text, keep the machine responsive during sequential indexing).
var ortThreads = 2

func numThreads() int { return ortThreads }

// Close releases both ONNX claude-mem.
func (e *ImageEmbedder) Close() {
	if e.imgSess != nil {
		_ = e.imgSess.Destroy()
		e.imgSess = nil
	}
	if e.txtSess != nil {
		_ = e.txtSess.Destroy()
		e.txtSess = nil
	}
}

// Dim returns the embedding dimension (768).
func (e *ImageEmbedder) Dim() int { return EmbedDim }

// ModelVersion returns the pinned model version string.
func (e *ImageEmbedder) ModelVersion() string { return ModelVersion }

// EmbedImage preprocesses an image file and returns its 768-dim embedding.
// The output is L2-normalized (SigLIP produces normalized embeddings).
func (e *ImageEmbedder) EmbedImage(path string) ([]float32, error) {
	tensor, err := LoadAndPreprocess(path)
	if err != nil {
		return nil, fmt.Errorf("preprocess image %s: %w", path, err)
	}
	return e.embedTensor(tensor)
}

// EmbedImageTensor embeds a preprocessed image tensor (150528 float32 values,
// range [-1, 1]) and returns its 768-dim embedding.
func (e *ImageEmbedder) EmbedImageTensor(tensor []float32) ([]float32, error) {
	if len(tensor) != 3*224*224 {
		return nil, fmt.Errorf("expected %d float32 values, got %d", 3*224*224, len(tensor))
	}
	return e.embedTensor(tensor)
}

// embedTensor runs the SigLIP vision encoder on a preprocessed tensor.
func (e *ImageEmbedder) embedTensor(tensor []float32) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	pixelTensor, err := onnxruntime.NewTensor[float32](
		onnxruntime.Shape{1, 3, 224, 224}, tensor,
	)
	if err != nil {
		return nil, fmt.Errorf("pixel tensor: %w", err)
	}

	dummyIDs := []int64{1}
	idTensor, err := onnxruntime.NewTensor[int64](onnxruntime.Shape{1, 1}, dummyIDs)
	if err != nil {
		return nil, fmt.Errorf("input_ids tensor: %w", err)
	}

	outData := make([]float32, EmbedDim)
	outTensor, err := onnxruntime.NewTensor[float32](
		onnxruntime.Shape{1, int64(EmbedDim)}, outData,
	)
	if err != nil {
		return nil, fmt.Errorf("output tensor: %w", err)
	}

	err = e.imgSess.Run(
		[]onnxruntime.Value{pixelTensor, idTensor},
		[]onnxruntime.Value{outTensor},
	)
	if err != nil {
		return nil, fmt.Errorf("SigLIP image run: %w", err)
	}

	return l2Normalize(outData), nil
}

// EmbedText embeds text with SigLIP's text encoder for cross-modal queries.
// Produces a 768-dim vector in the SAME embedding space as image vectors.
func (e *ImageEmbedder) EmbedText(text string) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	ids, _, dropped, err := e.tok.Encode(text)
	if err != nil {
		return nil, fmt.Errorf("tokenize: %w", err)
	}
	if dropped > 0 {
		fmt.Fprintf(os.Stderr, "WARN: SigLIP text truncated from %d to %d tokens\n",
			len(ids)+dropped, MaxTokens)
	}

	// Dummy image input (required by combined model).
	dummyPixels := make([]float32, 3*224*224)
	pixelTensor, err := onnxruntime.NewTensor[float32](
		onnxruntime.Shape{1, 3, 224, 224}, dummyPixels,
	)
	if err != nil {
		return nil, fmt.Errorf("pixel tensor: %w", err)
	}

	idTensor, err := onnxruntime.NewTensor[int64](
		onnxruntime.Shape{1, int64(len(ids))}, ids,
	)
	if err != nil {
		return nil, fmt.Errorf("input_ids tensor: %w", err)
	}

	outData := make([]float32, EmbedDim)
	outTensor, err := onnxruntime.NewTensor[float32](
		onnxruntime.Shape{1, int64(EmbedDim)}, outData,
	)
	if err != nil {
		return nil, fmt.Errorf("output tensor: %w", err)
	}

	err = e.txtSess.Run(
		[]onnxruntime.Value{pixelTensor, idTensor},
		[]onnxruntime.Value{outTensor},
	)
	if err != nil {
		return nil, fmt.Errorf("SigLIP text run: %w", err)
	}

	return l2Normalize(outData), nil
}

// l2Normalize returns an L2-normalized copy of v.
func l2Normalize(v []float32) []float32 {
	var sumSq float64
	for _, x := range v {
		sumSq += float64(x) * float64(x)
	}
	norm := math.Sqrt(sumSq)
	if norm < 1e-12 {
		return v
	}
	out := make([]float32, len(v))
	inv := float32(1.0 / norm)
	for i, x := range v {
		out[i] = x * inv
	}
	return out
}

// init pins the runtime GOOS for the shared-library path hint.
var _ = runtime.GOOS
