package embedder

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"

	onnxruntime "github.com/yalue/onnxruntime_go"
)

// Dim is the embedding dimension produced by Nomic-embed-text-v1.5.
const Dim = 768

// ModelVersion is the pinned model identifier. It is written into every chunk's
// metadata at index time and checked at query time for drift
// (quiet-criteria.md §6.2: hard-error on model_version mismatch, no silent
// fallback to stale vectors).
const ModelVersion = "nomic-embed-text-v1.5@onnx-fp16"

// DefaultModelDir is the canonical on-disk model location (decision D-13).
func DefaultModelDir() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, ".local", "share", "rag", "models", "nomic-embed-text-v1.5")
	}
	return filepath.Join(".local", "share", "rag", "models", "nomic-embed-text-v1.5")
}

// DefaultONNXPath is the model file inside DefaultModelDir.
func DefaultONNXPath() string {
	return filepath.Join(DefaultModelDir(), "onnx", "model_fp16.onnx")
}

// runtimeMu serializes ONNX Runtime environment init across goroutines. ORT's
// environment is process-global; we init exactly once.
var (
	runtimeMu     sync.Mutex
	runtimeInited bool
)

// initRuntime initializes the ONNX Runtime shared library + environment exactly
// once. It looks for libonnxruntime via (1) RAG_ORT_LIB env, (2) the canonical
// extracted-lib location (~/.local/share/rag/onnxruntime-lib), then falls back
// to ORT's default discovery. Idempotent and goroutine-safe.
func initRuntime() error {
	runtimeMu.Lock()
	defer runtimeMu.Unlock()
	if runtimeInited {
		return nil
	}

	// 1. Explicit override.
	if p := os.Getenv("RAG_ORT_LIB"); p != "" {
		onnxruntime.SetSharedLibraryPath(p)
	} else if home, err := os.UserHomeDir(); err == nil {
		// 2. Canonical extracted-lib location.
		libDir := filepath.Join(home, ".local", "share", "rag", "onnxruntime-lib")
		cand := filepath.Join(libDir, "libonnxruntime.so")
		if _, err := os.Stat(cand); err == nil {
			onnxruntime.SetSharedLibraryPath(cand)
		}
		// On Linux we also rely on LD_LIBRARY_PATH; the stat check is best-effort.
	}

	if err := onnxruntime.InitializeEnvironment(); err != nil {
		return fmt.Errorf("onnxruntime initialize: %w", err)
	}
	runtimeInited = true
	return nil
}

// Embedder runs the Nomic ONNX model in-process. It is safe for concurrent use
// after construction: each EmbedDocument/EmbedQuery call uses its own
// input/output tensors.
type Embedder struct {
	modelDir string
	tok      *Tokenizer
	onnxPath string

	sess *onnxruntime.DynamicAdvancedSession
}

// New loads the model + tokenizer from modelDir and returns a ready Embedder.
// modelDir must contain onnx/model_fp16.onnx, vocab.txt (and ideally
// tokenizer.json for the Python reference harness).
func New(modelDir string) (*Embedder, error) {
	if err := initRuntime(); err != nil {
		return nil, err
	}

	onnxPath := filepath.Join(modelDir, "onnx", "model_fp16.onnx")
	if _, err := os.Stat(onnxPath); err != nil {
		// Allow either the directory or the file to be passed.
		if _, err2 := os.Stat(modelDir); err2 == nil && filepath.Ext(modelDir) == ".onnx" {
			onnxPath = modelDir
		} else {
			return nil, fmt.Errorf("model not found at %s: %w", onnxPath, err)
		}
	}

	tok, err := LoadTokenizer(modelDir)
	if err != nil {
		return nil, err
	}

	// One persistent session with a bounded intra-op thread count. ORT defaults
	// to ALL cores per inference (~14 threads here); during a sequential index
	// that thrashes the machine (load 19+) and makes each embed ~400ms. Capping
	// at 2 threads keeps wall-clock close to the 16ms single-thread compute
	// while leaving the rest of the system responsive.
	opts, err := onnxruntime.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("session options: %w", err)
	}
	defer opts.Destroy()
	if err := opts.SetIntraOpNumThreads(numThreads()); err != nil {
		return nil, fmt.Errorf("set threads: %w", err)
	}

	// One persistent session. The ORT buffer-reuse panic ([ :1215 ] cap 1212)
	// was traced to a tokenizer Ids/AttentionMask length divergence (fixed in
	// Encode), NOT to session reuse — a 4096-length single-session sweep
	// showed no cross-length panic. A single session gives ~16ms p95 (session
	// creation ~350ms must NOT be paid per call).
	sess, err := onnxruntime.NewDynamicAdvancedSession(
		onnxPath,
		[]string{"input_ids", "attention_mask", "token_type_ids"},
		[]string{"last_hidden_state"},
		opts,
	)
	if err != nil {
		return nil, fmt.Errorf("onnx session: %w", err)
	}

	return &Embedder{modelDir: modelDir, tok: tok, onnxPath: onnxPath, sess: sess}, nil
}

// ortuThreads is the ORT intra-op thread count. Default 2: measured
// 2026-11-26, going 1 -> 2 threads kept peak RSS flat (2.69GB -> 2.74GB) while
// halving index wall time (420s -> 235s). Threads are nearly free in memory;
// the pool width is what costs, so take the cheap win here and tune workers
// via --workers instead. Raise with --threads on a quiet box.
var ortuThreads = 2

// SetNumThreads overrides the ORT intra-op thread count (must be called before
// New).
func SetNumThreads(n int) {
	if n > 0 {
		ortuThreads = n
	}
}

func numThreads() int { return ortuThreads }

// Close releases the ONNX session. Safe to call multiple times.
func (e *Embedder) Close() {
	if e.sess != nil {
		_ = e.sess.Destroy()
		e.sess = nil
	}
}

// ModelDir returns the directory the model was loaded from.
func (e *Embedder) ModelDir() string { return e.modelDir }

// Dim returns the embedding dimension (768).
func (e *Embedder) Dim() int { return Dim }

// ModelVersion returns the pinned model version string.
func (e *Embedder) ModelVersion() string { return ModelVersion }

// EmbedDocument embeds text as a document (search_document: prefix).
func (e *Embedder) EmbedDocument(text string) ([]float32, error) {
	return e.embed(ApplyDocPrefix(text))
}

// EmbedQuery embeds text as a query (search_query: prefix).
func (e *Embedder) EmbedQuery(text string) ([]float32, error) {
	return e.embed(ApplyQueryPrefix(text))
}

// embed runs the full pipeline: tokenize -> truncate -> ONNX inference ->
// mean-pool over attention mask -> L2-normalize -> 768-dim float32.
func (e *Embedder) embed(prefixed string) ([]float32, error) {
	ids, attention, dropped, err := e.tok.Encode(prefixed)
	if err != nil {
		return nil, err
	}
	if dropped > 0 {
		fmt.Fprintf(os.Stderr, "WARN: input truncated from %d to %d tokens (exceeds Nomic v1.5 RoPE window)\n",
			len(ids)+dropped, MaxInputTokens)
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("empty token sequence")
	}

	seqLen := len(ids)
	shape := onnxruntime.Shape{1, int64(seqLen)}
	inputIDs, err := onnxruntime.NewTensor[int64](shape, toInt64(ids))
	if err != nil {
		return nil, fmt.Errorf("input_ids tensor: %w", err)
	}
	attMask, err := onnxruntime.NewTensor[int64](shape, toInt64(attention))
	if err != nil {
		return nil, fmt.Errorf("attention_mask tensor: %w", err)
	}
	ttIDs, err := onnxruntime.NewTensor[int64](shape, tokenTypeIDs(seqLen))
	if err != nil {
		return nil, fmt.Errorf("token_type_ids tensor: %w", err)
	}

	outShape := onnxruntime.Shape{1, int64(seqLen), Dim}
	outData := make([]float32, seqLen*Dim)
	outTensor, err := onnxruntime.NewTensor[float32](outShape, outData)
	if err != nil {
		return nil, fmt.Errorf("output tensor: %w", err)
	}

	// One persistent session, exact-length tensors. (Bucketing to 256 multiples
	// made ORT compute 256-length attention even for 7-token inputs — ~225ms
	// instead of 16ms. Exact length is fast; the mask-length guard in Encode
	// prevents the ids/attention divergence that caused the earlier panic.)
	//
	// MEASURED 2026-11-20 (leak hypothesis tested, NOT confirmed): 4x the work
	// (40 -> 160 files, 150 -> 600 chunks) left peak RSS flat at ~783MB, so the
	// tensors built per call are NOT leaking. 783MB is the ONNX session's own
	// arena (two pool sessions => two arenas; check `rag index --workers N` RSS
	// before raising the pool size on a small machine).
	//
	// MEASURED 2026-11-26 on a full corpus (`index sessions`, 1110 files,
	// 9638 chunks, 2 workers): RSS settled at ~6.1GB and stayed flat across
	// three samples 30s apart, held for the whole 34-minute run. So it is not
	// a leak, but the 783MB figure above is for a short burst on small inputs
	// and understates a real full-corpus run by ~8x. Budget ~3GB per worker
	// for a corpus of long inputs, not ~400MB.
	if err := e.sess.Run(
		[]onnxruntime.Value{inputIDs, attMask, ttIDs},
		[]onnxruntime.Value{outTensor},
	); err != nil {
		return nil, fmt.Errorf("onnx run: %w", err)
	}

	return meanPoolAndNormalize(outData, attention, seqLen, Dim), nil
}

// meanPoolAndNormalize applies mean-pooling over the attention mask and
// L2-normalizes the result. hidden is (seqLen x dim) row-major; attention is
// length seqLen (1 = valid, 0 = pad).
func meanPoolAndNormalize(hidden []float32, attention []int, seqLen, dim int) []float32 {
	vec := make([]float32, dim)
	var count float32
	for i := 0; i < seqLen; i++ {
		if attention[i] == 1 {
			count++
			base := i * dim
			for j := 0; j < dim; j++ {
				vec[j] += hidden[base+j]
			}
		}
	}
	if count < 1e-9 {
		count = 1e-9
	}
	var sumSq float64
	for j := range vec {
		v := vec[j] / count
		vec[j] = v
		sumSq += float64(v) * float64(v)
	}
	norm := math.Sqrt(sumSq)
	if norm < 1e-12 {
		norm = 1e-12
	}
	inv := float32(1.0 / norm)
	for j := range vec {
		vec[j] *= inv
	}
	return vec
}

// init pins the runtime GOOS for the shared-library path hint.
var _ = runtime.GOOS
