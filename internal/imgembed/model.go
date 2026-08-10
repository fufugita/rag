// Package imgembed provides image embedding via SigLIP ONNX for the RAG
// multimodal pipeline. It is parallel to internal/embedder (text-only, Nomic)
// and produces 768-dim vectors in a separate embedding space.
package imgembed

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"

	onnxruntime "github.com/yalue/onnxruntime_go"
)

// EmbedDim is the embedding dimension produced by SigLIP base-patch16-224.
const EmbedDim = 768

// ModelVersion is the pinned model identifier for SigLIP image embeddings.
const ModelVersion = "siglip-base-patch16-224@onnx"

// DefaultModelDir is the canonical on-disk model location.
func DefaultModelDir() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, ".local", "share", "rag", "models", "siglip-base-patch16-224")
	}
	return filepath.Join(".local", "share", "rag", "models", "siglip-base-patch16-224")
}

// DefaultONNXPath is the model file inside DefaultModelDir.
func DefaultONNXPath() string {
	return filepath.Join(DefaultModelDir(), "model.onnx")
}

// DefaultTokenizerPath is the tokenizer file inside DefaultModelDir.
func DefaultTokenizerPath() string {
	return filepath.Join(DefaultModelDir(), "tokenizer.json")
}

// initORT serializes ONNX Runtime environment init across goroutines.
// ORT's environment is process-global; we init exactly once. Same logic as
// embedder.initRuntime — looks for libonnxruntime via (1) RAG_ORT_LIB env,
// (2) the canonical extracted-lib location, then falls back to ORT default.
var (
	ortMu     sync.Mutex
	ortInited bool
)

func initORT() error {
	ortMu.Lock()
	defer ortMu.Unlock()
	if ortInited {
		return nil
	}

	if p := os.Getenv("RAG_ORT_LIB"); p != "" {
		onnxruntime.SetSharedLibraryPath(p)
	} else if home, err := os.UserHomeDir(); err == nil {
		libDir := filepath.Join(home, ".local", "share", "rag", "onnxruntime-lib")
		cand := filepath.Join(libDir, "libonnxruntime.so")
		if _, err := os.Stat(cand); err == nil {
			onnxruntime.SetSharedLibraryPath(cand)
		}
	}

	if err := onnxruntime.InitializeEnvironment(); err != nil {
		return fmt.Errorf("onnxruntime initialize: %w", err)
	}
	ortInited = true
	return nil
}
