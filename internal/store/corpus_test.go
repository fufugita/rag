package store

import (
	"path/filepath"
	"testing"
)

func TestCorpusFilter(t *testing.T) {
	s, _ := Open(filepath.Join(t.TempDir(), "c.db"))
	defer s.Close()

	// Chunks from two corpora (distinct content hashes).
	_ = s.UpsertChunk(Chunk{ID: "w1", SourcePath: "/p/a.md", SourceCorpus: "wiki", SHA256: "sha-wiki", ModelVersion: "m", Vector: makeVec(1, 0)})
	_ = s.UpsertChunk(Chunk{ID: "c1", SourcePath: "claude-mem://p/1", SourceCorpus: "claude-mem", SHA256: "sha-claude", ModelVersion: "m", Vector: makeVec(0, 1)})

	// CountByCorpus.
	counts, err := s.CountByCorpus()
	if err != nil {
		t.Fatal(err)
	}
	if counts["wiki"] != 1 || counts["claude-mem"] != 1 {
		t.Errorf("counts = %v", counts)
	}

	// GetAll filter.
	wiki, _ := s.GetAll("wiki")
	if len(wiki) != 1 || wiki[0].ID != "w1" {
		t.Errorf("wiki filter = %+v", wiki)
	}
	all, _ := s.GetAll("all")
	if len(all) != 2 {
		t.Errorf("all = %d", len(all))
	}

	// Search filter: query [1,0] should hit wiki chunk within wiki corpus.
	hits, err := s.Search(makeVec(1, 0), 5, []string{"wiki"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 1 || hits[0].Chunk.ID != "w1" {
		t.Errorf("wiki search = %+v", hits)
	}
	// Search all should return both.
	hitsAll, _ := s.Search(makeVec(1, 0), 5, nil, nil)
	if len(hitsAll) != 2 {
		t.Errorf("all search = %d hits", len(hitsAll))
	}

	// Per-corpus corpus hash.
	hw, _ := s.CorpusHash("wiki")
	hc, _ := s.CorpusHash("claude-mem")
	if hw == hc {
		t.Errorf("per-corpus hashes should differ: %s == %s", hw, hc)
	}
	// Corpus hash filtered only counts that corpus's entries.
	hAll, _ := s.CorpusHash()
	if hAll == hw {
		t.Errorf("all-corpus hash should differ from wiki-only")
	}
}

func TestFederatedRanking(t *testing.T) {
	s, _ := Open(filepath.Join(t.TempDir(), "fr.db"))
	defer s.Close()

	// Two chunks: a mempalace chunk with a HIGHER raw cosine, and a wiki chunk
	// with a slightly LOWER raw cosine. With trust weights, the wiki chunk
	// should outrank the mempalace one (3d).
	// query = [1, 0, 0, ...]
	// wiki chunk   = [0.99, 0.14, 0, ...]  -> cos ~0.99, weighted 1.0  => 0.99
	// mempalace    = [1.0, 0.0, 0, ...]    -> cos 1.00, weighted 0.95 => 0.95
	wikiV := make([]float32, Dim)
	wikiV[0], wikiV[1] = 0.99, 0.141 // unit-ish
	mpV := make([]float32, Dim)
	mpV[0] = 1.0
	_ = s.UpsertChunk(Chunk{ID: "wk", SourcePath: "/p/wiki.md", SourceCorpus: "wiki", ModelVersion: "m", Vector: wikiV})
	_ = s.UpsertChunk(Chunk{ID: "mp", SourcePath: "mempalace://d/1", SourceCorpus: "mempalace", ModelVersion: "m", Vector: mpV})

	query := make([]float32, Dim)
	query[0] = 1.0

	// Without weights: mempalace (cos 1.0) ranks first.
	noW, _ := s.Search(query, 2, nil, nil)
	if noW[0].Chunk.ID != "mp" {
		t.Errorf("unweighted top = %s, want mp (raw cos 1.0)", noW[0].Chunk.ID)
	}
	// With weights: wiki (0.99 * 1.0 = 0.99) > mempalace (1.0 * 0.95 = 0.95).
	w, _ := s.Search(query, 2, nil, DefaultTrustWeights)
	if w[0].Chunk.ID != "wk" {
		t.Errorf("weighted top = %s (score %.4f), want wk (score 0.99)", w[0].Chunk.ID, w[0].Score)
	}
}

func TestCorpusHashChangesOnCorpusAdd(t *testing.T) {
	s, _ := Open(filepath.Join(t.TempDir(), "c2.db"))
	defer s.Close()
	_ = s.UpsertChunk(Chunk{ID: "w1", SourcePath: "/p/a.md", SourceCorpus: "wiki", ChunkTotal: 1, ModelVersion: "m", Vector: makeVec(1, 0)})
	h1, _ := s.CorpusHash("wiki")
	// Add a second chunk to the same file (chunk_total goes 1 -> 2), changing the hash.
	_ = s.UpsertChunk(Chunk{ID: "w2", SourcePath: "/p/a.md", SourceCorpus: "wiki", ChunkTotal: 2, ModelVersion: "m", Vector: makeVec(0, 1)})
	h2, _ := s.CorpusHash("wiki")
	if h1 == h2 {
		t.Errorf("corpus hash should change when a file's chunk_total changes")
	}
}
