package store

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestOpenMigrateUpsertSearch(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "test.db")
	s, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	// Upsert two chunks with known vectors.
	v1 := makeVec(0, 1) // [1,0,0,...]
	v2 := makeVec(1, 0) // [0,1,0,...]
	_ = s.UpsertChunk(Chunk{
		ID: "a1", SourcePath: "/p/a.md", Section: "H2: A", Text: "alpha",
		SHA256: "sha-a", MTime: 1, ModelVersion: "m1", Vector: v1,
	})
	_ = s.UpsertChunk(Chunk{
		ID: "b2", SourcePath: "/p/b.md", Section: "H2: B", Text: "beta",
		SHA256: "sha-b", MTime: 2, ModelVersion: "m1", Vector: v2,
	})

	n, _ := s.Count()
	if n != 2 {
		t.Fatalf("count = %d, want 2", n)
	}

	// Search for v1: should rank chunk a1 first.
	query := v1
	hits, err := s.Search(query, 2, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 2 {
		t.Fatalf("search returned %d hits, want 2", len(hits))
	}
	if hits[0].Chunk.ID != "a1" {
		t.Errorf("top hit = %s, want a1 (closest to [1,0,0...])", hits[0].Chunk.ID)
	}
	if hits[0].Score < 0.99 {
		t.Errorf("top score = %f, want ~1.0 for identical vector", hits[0].Score)
	}

	// Upsert same ID = replace (idempotent).
	_ = s.UpsertChunk(Chunk{
		ID: "a1", SourcePath: "/p/a.md", Section: "H2: A", Text: "alpha v2",
		SHA256: "sha-a2", MTime: 3, ModelVersion: "m1", Vector: v1,
	})
	n, _ = s.Count()
	if n != 2 {
		t.Fatalf("count after replace = %d, want 2", n)
	}

	// Delete by source.
	if err := s.DeleteChunksBySource("/p/a.md"); err != nil {
		t.Fatal(err)
	}
	n, _ = s.Count()
	if n != 1 {
		t.Fatalf("count after delete = %d, want 1", n)
	}
}

func TestCorpusHashDeterministic(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "hash.db")
	s, _ := Open(dbPath)
	defer s.Close()
	_ = s.UpsertChunk(Chunk{ID: "a", SourcePath: "/p/a.md", SHA256: "sha-a", ChunkTotal: 2, Vector: makeVec(0, 1)})
	_ = s.UpsertChunk(Chunk{ID: "b", SourcePath: "/p/a.md", SHA256: "sha-a", ChunkTotal: 2, Vector: makeVec(1, 0)})
	_ = s.UpsertChunk(Chunk{ID: "c", SourcePath: "/p/b.md", SHA256: "sha-b", ChunkTotal: 1, Vector: makeVec(0, 1)})

	h1, _ := s.CorpusHash()
	h2, _ := s.CorpusHash()
	if h1 != h2 {
		t.Errorf("corpus hash not deterministic: %s vs %s", h1, h2)
	}
	if len(h1) != 64 {
		t.Errorf("corpus hash len = %d, want 64 hex", len(h1))
	}
}

func TestVectorEncodeDecode(t *testing.T) {
	v := []float32{1.5, -2.25, 3.75, 0}
	enc := encodeVector(v)
	dec := decodeVector(enc)
	if len(dec) != len(v) {
		t.Fatalf("decode len %d != %d", len(dec), len(v))
	}
	for i := range v {
		if math.Abs(float64(dec[i]-v[i])) > 1e-6 {
			t.Errorf("idx %d: %f != %f", i, dec[i], v[i])
		}
	}
}

// makeVec builds a 768-dim unit vector with the given first-two values
// (normalized), all other dims 0.
func makeVec(a, b float64) []float32 {
	v := make([]float32, Dim)
	norm := math.Sqrt(a*a + b*b)
	if norm < 1e-9 {
		norm = 1
	}
	v[0] = float32(a / norm)
	v[1] = float32(b / norm)
	return v
}

var _ = os.TempDir
