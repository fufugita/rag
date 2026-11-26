package store

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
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

// --- T6-E2: tie ordering before top-k truncation (2026-10-13) ---
//
// Root review: Search sorted score-only and truncated BEFORE the eval-side
// chunk-ID tie rule ran, so an equal-score tie at the k/k+1 boundary was
// resolved by unspecified slice order — different runs could keep different
// chunks. Ranking must be score-desc/chunk-ID-asc BEFORE truncation.

// tieChunks builds 12 chunks: c01..c09 have score ~0.95 (descending via
// vector), c10 and c11 share an EXACT score at the rank-10/11 boundary, c12
// is lowest. With k=10, exactly one of {c10, c11} survives: it must be c10
// (chunk-ID asc), deterministically, regardless of DB insertion order.
func tieChunks(t *testing.T, s *Store) []float32 {
	t.Helper()
	// 4-dim vectors: query is [1,0,0,0]; score = cosine → first component.
	// c01..c09: scores 0.90..0.98 strictly descending.
	// c10/c11: identical vector → identical score (the tie).
	// c12: 0.10, always below the cut.
	type spec struct {
		id string
		v  float32
	}
	specs := []spec{
		{"c01", 0.98}, {"c02", 0.97}, {"c03", 0.96}, {"c04", 0.95},
		{"c05", 0.94}, {"c06", 0.93}, {"c07", 0.92}, {"c08", 0.91},
		{"c09", 0.90},
		{"c10", 0.80}, {"c11", 0.80}, // the exact tie at ranks 10/11
		{"c12", 0.10},
	}
	query := []float32{1, 0, 0, 0}
	for _, sp := range specs {
		vec := []float32{sp.v, 0.1, 0.1, 0.1}
		if err := s.UpsertChunk(Chunk{
			ID: sp.id, SourcePath: "/p/" + sp.id + ".md", Section: "s", Text: "t" + sp.id,
			SHA256: "sha-" + sp.id, MTime: 1, ModelVersion: "m1", Vector: vec,
		}); err != nil {
			t.Fatal(err)
		}
	}
	return query
}

// TestSearchTieTruncatedDeterministically: the rank-10/11 equal-score tie
// must always resolve to the lower chunk ID (c10), never c11, and the full
// result order must be stable across repeated searches of the same store.
func TestSearchTieTruncatedDeterministically(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "tie.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	query := tieChunks(t, s)

	hits, err := s.Search(query, 10, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 10 {
		t.Fatalf("got %d hits, want 10", len(hits))
	}
	want := []string{"c01", "c02", "c03", "c04", "c05", "c06", "c07", "c08", "c09", "c10"}
	for i, w := range want {
		if hits[i].Chunk.ID != w {
			t.Fatalf("pos %d: got %s, want %s (full: %s)", i, hits[i].Chunk.ID, w, hitIDs(hits))
		}
	}
	// Repeated searches of the same store must be identical.
	for run := 0; run < 20; run++ {
		h2, err := s.Search(query, 10, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if got, wantIDs := hitIDs(h2), hitIDs(hits); got != wantIDs {
			t.Fatalf("run %d: %s != %s", run, got, wantIDs)
		}
	}
}

// TestRankAndTruncateInsertionOrderInvariant: the same 12 hits presented in
// every permutation of chunk-ID order must truncate to the identical top-10.
// (GetAll row order is unspecified; ranking must not inherit it.)
func TestRankAndTruncateInsertionOrderInvariant(t *testing.T) {
	// All 3,628,800 orderings is too many; test deterministic rotations and
	// reversals of a base order plus a seeded shuffle sweep.
	build := func(order []string) []Hit {
		scores := map[string]float64{}
		ids := []string{"c01", "c02", "c03", "c04", "c05", "c06", "c07", "c08", "c09", "c10", "c11", "c12"}
		for i, id := range ids {
			if i < 9 {
				scores[id] = 0.98 - float64(i)*0.01
			} else if id == "c10" || id == "c11" {
				scores[id] = 0.80
			} else {
				scores[id] = 0.10
			}
		}
		hits := make([]Hit, len(order))
		for i, id := range order {
			hits[i] = Hit{Chunk: Chunk{ID: id}, Score: scores[id]}
		}
		return hits
	}
	base := []string{"c01", "c02", "c03", "c04", "c05", "c06", "c07", "c08", "c09", "c10", "c11", "c12"}
	wantTop10 := "c01,c02,c03,c04,c05,c06,c07,c08,c09,c10"

	orders := [][]string{}
	orders = append(orders, base)
	rev := append([]string(nil), base...)
	for i, j := 0, len(rev)-1; i < j; i, j = i+1, j-1 {
		rev[i], rev[j] = rev[j], rev[i]
	}
	orders = append(orders, rev)
	// rotations with the tie pair adjacent at the boundary
	rot := append([]string{"c11", "c10"}, base[:9]...)
	orders = append(orders, rot)
	rng := rand.New(rand.NewSource(42))
	for n := 0; n < 200; n++ {
		sh := append([]string(nil), base...)
		rng.Shuffle(len(sh), func(i, j int) { sh[i], sh[j] = sh[j], sh[i] })
		orders = append(orders, sh)
	}
	for i, order := range orders {
		got := RankAndTruncate(build(order), 10)
		ids := make([]string, len(got))
		for j, h := range got {
			ids[j] = h.Chunk.ID
		}
		if s := strings.Join(ids, ","); s != wantTop10 {
			t.Fatalf("order %d: top10 = %s, want %s", i, s, wantTop10)
		}
	}
}

// TestRankAndTruncateKBoundary: k = len, k > len, and k = 0 conventions.
func TestRankAndTruncateKBoundary(t *testing.T) {
	hits := []Hit{
		{Chunk: Chunk{ID: "b"}, Score: 0.5},
		{Chunk: Chunk{ID: "a"}, Score: 0.9},
		{Chunk: Chunk{ID: "c"}, Score: 0.5},
	}
	got := RankAndTruncate(append([]Hit(nil), hits...), 10)
	if len(got) != 3 || got[0].Chunk.ID != "a" || got[1].Chunk.ID != "b" || got[2].Chunk.ID != "c" {
		t.Fatalf("k>len: got %s", hitIDs(got))
	}
	got = RankAndTruncate(append([]Hit(nil), hits...), 2)
	if hitIDs(got) != "a,b" {
		t.Fatalf("k=2: got %s, want a,b", hitIDs(got))
	}
	got = RankAndTruncate(append([]Hit(nil), hits...), 0)
	if hitIDs(got) != "a,b,c" {
		t.Fatalf("k=0: got %s (RankAndTruncate must not truncate below what caller re-checks; store.Search clamps k first)", hitIDs(got))
	}
}

func hitIDs(hits []Hit) string {
	ids := make([]string, len(hits))
	for i, h := range hits {
		ids[i] = h.Chunk.ID
	}
	return strings.Join(ids, ",")
}

// TestFileEntriesOnePerFileWithRealHash covers the repair state: a file whose
// chunks disagree about sha256 because some were written before the hash fix
// (blank) and some after (real). FileEntries used to group by sha256 as well,
// returning two rows for the file; the caller keeps the last into a map, so if
// the blank row came last the file looked unindexed and was re-embedded on
// every run forever.
func TestFileEntriesOnePerFileWithRealHash(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "t.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	path := "/x/a.md"
	for _, c := range []Chunk{
		{ID: "1", SourcePath: path, SourceCorpus: "sessions", SHA256: "", Vector: []float32{1, 0}, ChunkTotal: 2},
		{ID: "2", SourcePath: path, SourceCorpus: "sessions", SHA256: "realhash", Vector: []float32{0, 1}, ChunkTotal: 2},
	} {
		if err := s.UpsertChunk(c); err != nil {
			t.Fatal(err)
		}
	}

	fe, err := s.FileEntries("sessions")
	if err != nil {
		t.Fatal(err)
	}
	if len(fe) != 1 {
		t.Fatalf("got %d entries for one file, want 1: %+v", len(fe), fe)
	}
	if fe[0].SHA256 != "realhash" {
		t.Fatalf("sha=%q, want the non-empty hash", fe[0].SHA256)
	}
}
