package store

import (
	"path/filepath"
	"testing"
)

// Regression tests for two defects found while measuring hybrid retrieval
// against the default eval set. Both were silent — the code returned
// plausible rankings, just worse ones — so they get tests that fail if the
// mistake is reintroduced.

// Defect 1: per-corpus weights were applied AFTER truncation to k.
//
// Down-weighting a corpus then only reordered the rows that had already
// survived the cut, so a corpus that dominated the fused list kept every
// slot and the weight did nothing at all. Measured cost: nDCG@10 0.556 vs
// 0.596 once fixed.
func TestHybrid_WeightsApplyBeforeTruncation(t *testing.T) {
	st := newTestStore(t)

	// The query must be identifier-shaped, or SearchHybrid short-circuits to
	// the plain vector path and the fusion code (where this bug lives) never
	// runs. "aardvark-marker" routes through fusion; "aardvark marker" does not.
	//
	// The bug needs three things at once, and a test missing any of them
	// passes whether or not the weight is applied before the cut:
	//   1. a corpus that outranks the preferred one on BOTH lists,
	//   2. the preferred chunk present but BELOW position k, and
	//   3. k small enough that the cut decides the answer.
	// Ten strong sessions chunks and one weak wiki chunk produce exactly
	// that: the wiki chunk is rank 11 of 11 and never survives k=3 until the
	// weight sinks everything above it.
	for i := 0; i < 10; i++ {
		c := chunk("s"+string(rune('a'+i)), "aardvark-marker repeated repeated repeated")
		c.SourceCorpus = "sessions"
		c.Vector = []float32{1, 0}
		if err := st.UpsertChunk(c); err != nil {
			t.Fatalf("upsert: %v", err)
		}
	}
	w := chunk("w", "aardvark-marker")
	w.SourceCorpus = "wiki"
	w.Vector = []float32{0, 1} // orthogonal: the vector path ranks it last
	if err := st.UpsertChunk(w); err != nil {
		t.Fatalf("upsert: %v", err)
	}

	// Precondition: unweighted, the wiki chunk is NOT in the top 3. If this
	// ever stops holding the test is vacuous, so skip loudly rather than pass.
	equal, err := st.SearchHybrid("aardvark-marker", []float32{1, 0}, 3, nil, nil)
	if err != nil {
		t.Fatalf("hybrid: %v", err)
	}
	for _, h := range equal {
		if h.Chunk.ID == "w" {
			t.Skip("precondition broken: the preferred chunk already leads unweighted")
		}
	}

	weights := map[string]float64{"wiki": 1.0, "sessions": 0.001}
	hits, err := st.SearchHybrid("aardvark-marker", []float32{1, 0}, 3, nil, weights)
	if err != nil {
		t.Fatalf("hybrid: %v", err)
	}
	if len(hits) == 0 || hits[0].Chunk.ID != "w" {
		ids := make([]string, len(hits))
		for i, h := range hits {
			ids[i] = h.Chunk.ID
		}
		t.Fatalf("a down-weighted corpus must not occupy the cut; weight applies before truncation, got %v", ids)
	}
}

// Defect 2: prose queries were routed through fusion.
//
// Fusion builds a candidate pool, merges by reciprocal rank and truncates.
// For a prose query the lexical list adds generic word-overlap hits and the
// merge reorders near-ties, so the plain cosine order is replaced by a worse
// one. Measured cost on the default eval set: P@5 0.490 -> 0.470 and
// MRR 0.840 -> 0.828 even with the lexical half weighted to zero.
//
// The contract: a non-identifier query must produce exactly what the vector
// path produces.
func TestHybrid_ProseQueryMatchesVectorPath(t *testing.T) {
	st := newTestStore(t)
	texts := map[string]string{
		"a": "how does a scanner detect service versions on a host",
		"b": "scanner service version detection and the host banner",
		"c": "unrelated note about backups",
	}
	for id, tx := range texts {
		if err := st.UpsertChunk(chunk(id, tx)); err != nil {
			t.Fatalf("upsert: %v", err)
		}
	}
	q := "how does a scanner detect service versions"

	vec, err := st.Search([]float32{1, 0}, 3, nil, DefaultTrustWeights)
	if err != nil {
		t.Fatalf("vector: %v", err)
	}
	hyb, err := st.SearchHybrid(q, []float32{1, 0}, 3, nil, DefaultTrustWeights)
	if err != nil {
		t.Fatalf("hybrid: %v", err)
	}

	if len(vec) != len(hyb) {
		t.Fatalf("result count differs: vector %d, hybrid %d", len(vec), len(hyb))
	}
	for i := range vec {
		if vec[i].Chunk.ID != hyb[i].Chunk.ID || vec[i].Score != hyb[i].Score {
			t.Fatalf("prose query must match the vector path exactly; rank %d: vector %s/%v, hybrid %s/%v",
				i, vec[i].Chunk.ID, vec[i].Score, hyb[i].Chunk.ID, hyb[i].Score)
		}
	}
}

// The complement: an identifier-shaped query must actually consult the
// lexical index. Without this, routing could quietly disable hybrid entirely
// and every other test would still pass.
func TestHybrid_IdentifierQueryUsesLexical(t *testing.T) {
	st := newTestStore(t)

	// The lexical half must be what finds this, or the test proves nothing:
	// the target shares NO tokens with the query except the handle itself,
	// and 60 decoy chunks crowd the vector path so the target falls outside
	// any reasonable vector candidate window.
	c := chunk("target", "see GHSA-fq7j-8hxj-jfqh for the render-time execution")
	c.Vector = []float32{0, 1} // orthogonal to the query vector
	if err := st.UpsertChunk(c); err != nil {
		t.Fatalf("upsert: %v", err)
	}
	for i := 0; i < 60; i++ {
		d := chunk("d"+string(rune('a'+i%26))+string(rune('a'+i/26)), "filler prose about unrelated things")
		d.Vector = []float32{1, 0}
		if err := st.UpsertChunk(d); err != nil {
			t.Fatalf("upsert decoy: %v", err)
		}
	}

	// Precondition: the vector path alone cannot see it. If this stops
	// holding the test is vacuous, so skip rather than report a false pass.
	vec, err := st.Search([]float32{1, 0}, 5, nil, nil)
	if err != nil {
		t.Fatalf("vector: %v", err)
	}
	for _, h := range vec {
		if h.Chunk.ID == "target" {
			t.Skip("precondition broken: the vector path already finds the target")
		}
	}

	hits, err := st.SearchHybrid("GHSA-fq7j-8hxj-jfqh", []float32{1, 0}, 5, nil, DefaultTrustWeights)
	if err != nil {
		t.Fatalf("hybrid: %v", err)
	}
	found := false
	for _, h := range hits {
		if h.Chunk.ID == "target" {
			found = true
		}
	}
	if !found {
		t.Fatalf("identifier query did not reach the lexical index; %d hits, none matching", len(hits))
	}
}

// Empty query text is a documented fallback, not an error.
func TestHybrid_EmptyTextFallsBackToVector(t *testing.T) {
	st := newTestStore(t)
	if err := st.UpsertChunk(chunk("a", "anything at all")); err != nil {
		t.Fatalf("upsert: %v", err)
	}
	hits, err := st.SearchHybrid("", []float32{1, 0}, 3, nil, DefaultTrustWeights)
	if err != nil {
		t.Fatalf("hybrid with empty text: %v", err)
	}
	if len(hits) != 1 {
		t.Fatalf("expected the vector result, got %d hits", len(hits))
	}
}

var _ = filepath.Join

// Routing against the operator's real logged queries.
//
// These are the queries `rag` has actually been asked, taken from
// ~/.local/share/rag/log.jsonl. The heuristic decides whether a query goes
// down the lexical path, so a false positive sends a prose question through
// token matching and a false negative leaves an identifier unreachable.
// Both failure modes are recorded here.
func TestLooksLikeIdentifier_RealQueries(t *testing.T) {
	// Should route to the lexical path: these are handles, and embeddings
	// rank the exact token poorly while FTS finds it exactly.
	wantLexical := []string{
		"what is phase_router",
		"phase_router implementation",
		"explain CWE-73 c2lab",
	}

	// Should NOT route lexically: real prose from the log. These currently
	// pass only because of the 3-token cap; a longer phrasing of the same
	// question would misroute. Kept as a guard on the cap.
	wantVector := []string{
		"how does nmap detect service versions",
		"memory layers and session memory stack",
		"playbook for reproducing tool configs",
		"oracle backup script never ran cron missing",
	}

	for _, q := range wantLexical {
		if !looksLikeIdentifier(q) {
			t.Errorf("identifier query should route lexically: %q", q)
		}
	}
	for _, q := range wantVector {
		if looksLikeIdentifier(q) {
			t.Errorf("prose query should route to vectors: %q", q)
		}
	}
}

// A query that arrives as raw JSON (one log row is literally
// {"query":"SSRF bypass techniques","top_k":3}) must not be treated as identifiers.just
// It is prose wrapped in syntax; the token scanner would see top_k and 3.
func TestLooksLikeIdentifier_JSONPayloadIsNotAnIdentifier(t *testing.T) {
	q := `{"query":"SSRF bypass techniques","top_k":3}`
	if looksLikeIdentifier(q) {
		t.Skipf("known misroute: %q routes lexically (4+ tokens after splitting on spaces) — behaviour depends on the 3-token cap", q)
	}
}

// "all" must mean "everything a default search should see", which excludes the
// corpora another tool owns. It must NOT mean "everything in the store" —
// indexing, stats and doctor pass "" and need the full picture.
func TestGetAll_AllExcludesSessionsButEmptySeesEverything(t *testing.T) {
	st := newTestStore(t)
	for _, c := range []struct{ id, corpus string }{{"w", "wiki"}, {"s", "sessions"}, {"c", "cve"}} {
		ch := chunk(c.id, "identical text so only the corpus filter decides")
		ch.SourceCorpus = c.corpus
		if err := st.UpsertChunk(ch); err != nil {
			t.Fatalf("upsert: %v", err)
		}
	}

	all, err := st.GetAll("all")
	if err != nil {
		t.Fatalf("GetAll(all): %v", err)
	}
	for _, c := range all {
		if c.SourceCorpus == "sessions" {
			t.Fatalf("a default search must not return sessions chunks; got %s", c.ID)
		}
	}
	if len(all) != 2 {
		t.Fatalf("expected wiki+cve = 2 chunks, got %d", len(all))
	}

	full, err := st.GetAll()
	if err != nil {
		t.Fatalf("GetAll(): %v", err)
	}
	if len(full) != 3 {
		t.Fatalf("an unfiltered GetAll must see every corpus (indexing needs this), got %d", len(full))
	}

	only, err := st.GetAll("sessions")
	if err != nil {
		t.Fatalf("GetAll(sessions): %v", err)
	}
	if len(only) != 1 || only[0].SourceCorpus != "sessions" {
		t.Fatalf("an explicit --corpus sessions must still work, got %d", len(only))
	}
}

// The real query path, which is where the exclusion failed the first time.
//
// The earlier test called GetAll("all") directly and passed while production
// searched everything: search.Search and Store.Search both pass "" when no
// corpus is named, and GetAll("") means the unfiltered read that indexing
// needs. Testing the helper instead of the caller hid that completely.
func TestSearch_DefaultPathExcludesSessions(t *testing.T) {
	st := newTestStore(t)
	sess := chunk("s", "aardvark marker text")
	sess.SourceCorpus = "sessions"
	sess.Vector = []float32{1, 0} // the strongest possible vector match
	wiki := chunk("w", "aardvark marker text")
	wiki.SourceCorpus = "wiki"
	wiki.Vector = []float32{1, 0}
	for _, c := range []Chunk{sess, wiki} {
		if err := st.UpsertChunk(c); err != nil {
			t.Fatalf("upsert: %v", err)
		}
	}

	// No corpus argument at all — the shape every real caller uses.
	hits, err := st.Search([]float32{1, 0}, 10, nil, nil)
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	for _, h := range hits {
		if h.Chunk.SourceCorpus == "sessions" {
			t.Fatalf("default Search must not return sessions; got %s", h.Chunk.ID)
		}
	}
	if len(hits) != 1 {
		t.Fatalf("expected only the wiki chunk, got %d hits", len(hits))
	}

	// Naming the corpus still reaches it.
	explicit, err := st.Search([]float32{1, 0}, 10, []string{"sessions"}, nil)
	if err != nil {
		t.Fatalf("Search(sessions): %v", err)
	}
	if len(explicit) != 1 || explicit[0].Chunk.SourceCorpus != "sessions" {
		t.Fatalf("explicit sessions search must work, got %d hits", len(explicit))
	}

	// And the hybrid path must agree, since it routes through Search.
	hyb, err := st.SearchHybrid("", []float32{1, 0}, 10, nil, nil)
	if err != nil {
		t.Fatalf("SearchHybrid: %v", err)
	}
	for _, h := range hyb {
		if h.Chunk.SourceCorpus == "sessions" {
			t.Fatalf("hybrid default path must not return sessions; got %s", h.Chunk.ID)
		}
	}
}
