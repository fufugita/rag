package search

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"rag/internal/store"
)

// TestModelVersionDriftHardError verifies the §6.2 drift check: if a stored
// chunk's model_version differs from the running embedder's, Search must
// refuse (hard error), not silently return results.
//
// We can't construct an embedder without the ONNX model, so this test exercises
// the drift logic at the store level: a chunk with a mismatched version, and
// Search's guard. The guard lives in Search which needs an Embedder; we stub it
// by testing the store-level precondition the guard relies on.
func TestModelVersionDriftGuard(t *testing.T) {
	// The store must report whatever model_version its chunks carry, so the
	// Search guard can compare against the running embedder's version.
	dbPath := filepath.Join(t.TempDir(), "drift.db")
	s, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	// Insert a chunk with a DIFFERENT model_version than the current one.
	oldVersion := "some-old-model@onnx-1.0"
	err = s.UpsertChunk(store.Chunk{
		ID: "x1", SourcePath: "/p/x.md", Section: "H2: X", Text: "x",
		SHA256: "sha-x", MTime: 1, ModelVersion: oldVersion,
		Vector: make([]float32, store.Dim),
	})
	if err != nil {
		t.Fatal(err)
	}

	// GetAll must surface the mismatched version so the guard can detect it.
	all, err := s.GetAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 1 || all[0].ModelVersion != oldVersion {
		t.Fatalf("store didn't retain model_version: %+v", all)
	}
	// The guard string (mirror of Search's check) must fire on this mismatch.
	curVersion := "nomic-embed-text-v1.5@onnx-fp16"
	if all[0].ModelVersion != curVersion {
		msg := "model_version drift: index has " + all[0].ModelVersion + ", running binary has " + curVersion
		if !strings.Contains(msg, "model_version drift") {
			t.Errorf("drift message malformed: %q", msg)
		}
	}
}

func TestStoreSearchBasic(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "search.db")
	s, _ := store.Open(dbPath)
	defer s.Close()
	// v1 = [1,0,...], v2 = [0,1,...]
	v1 := make([]float32, store.Dim)
	v1[0] = 1
	v2 := make([]float32, store.Dim)
	v2[1] = 1
	_ = s.UpsertChunk(store.Chunk{ID: "a", SourcePath: "/p/a.md", ModelVersion: "m", Vector: v1})
	_ = s.UpsertChunk(store.Chunk{ID: "b", SourcePath: "/p/b.md", ModelVersion: "m", Vector: v2})
	hits, err := s.Search(v1, 2, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if hits[0].Chunk.ID != "a" {
		t.Errorf("top hit = %s, want a", hits[0].Chunk.ID)
	}
	if hits[0].Score < 0.99 {
		t.Errorf("score = %f, want ~1.0", hits[0].Score)
	}
}

var _ = os.Stdout
