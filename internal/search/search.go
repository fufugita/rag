// Package search orchestrates semantic retrieval: embed a query with the
// asymmetric search_query: prefix, brute-force k-NN over the store, and return
// ranked hits. Enforces model-version pinning (§6.2) — a mismatch between the
// stored chunks' model_version and the running binary's is a HARD error.
package search

import (
	"fmt"
	"os"

	"rag/internal/embedder"
	"rag/internal/imgembed"
	"rag/internal/store"
)

// Search embeds query (search_query: prefix), runs k-NN, and returns ranked
// hits. It returns an error if the on-disk index's model_version differs from
// the running embedder's (quiet-criteria §6.2: no silent fallback to stale
// vectors). corpus filters to one source ("wiki" | "claude-mem" | "mempalace");
// empty or "all" searches everything.
func Search(e *embedder.Embedder, st *store.Store, query string, k int, corpus ...string) ([]store.Hit, error) {
	filter := ""
	if len(corpus) > 0 {
		filter = corpus[0]
	}
	// An empty filter means "every corpus a default search should see", which
	// is GetAll's "all" — NOT GetAll's "" (that one is the unfiltered read
	// indexing, stats and doctor rely on). Without this translation the
	// DefaultExcludedCorpora skip never fires on the real query path, which is
	// exactly what happened the first time this was wired.
	readFilter := filter
	if readFilter == "" {
		readFilter = "all"
	}

	// Drift check: model_version pinning. Only text-model chunks are compared
	// against the text embedder — image chunks (SigLIP) live in a different
	// embedding space and are served by SearchCrossModal, so they must not
	// trip the guard.
	//
	// GetAllVectors, not GetAll: the guard reads only model_version. This used
	// to pull every chunk body a second time — store.Search immediately
	// re-read the same rows — doubling the query's memory and I/O for a field
	// that lives in one column.
	all, err := st.GetAllVectors(readFilter)
	if err != nil {
		return nil, err
	}
	for _, c := range all {
		if c.ModelVersion == imgembed.ModelVersion {
			continue // image chunk — different embedding space, not a drift
		}
		if c.ModelVersion != e.ModelVersion() {
			return nil, fmt.Errorf(
				"model_version drift: index has %q, running binary has %q; run `rag index` to re-embed before searching (quiet-criteria §6.2)",
				c.ModelVersion, e.ModelVersion())
		}
	}

	// Embed the query.
	vec, err := e.EmbedQuery(query)
	if err != nil {
		return nil, fmt.Errorf("embed query: %w", err)
	}

	// k-NN with federated ranking (Phase 3d): apply per-corpus trust weights.
	if k <= 0 {
		k = 10
	}
	corpusArg := []string{}
	if filter != "" && filter != "all" {
		corpusArg = []string{filter}
	}
	// Retrieval mode. Hybrid is opt-in by environment so the eval harness can
	// measure both over one binary and one index; RAG_HYBRID=0 restores the
	// vector path without a rebuild. Default is vector-only until the eval
	// shows hybrid is at least as good on every metric.
	if os.Getenv("RAG_HYBRID") == "1" {
		hits, err := st.SearchHybrid(query, vec, k, corpusArg, store.DefaultTrustWeights)
		if err != nil {
			return nil, fmt.Errorf("hybrid search: %w", err)
		}
		return hits, nil
	}
	hits, err := st.Search(vec, k, corpusArg, store.DefaultTrustWeights)
	if err != nil {
		return nil, fmt.Errorf("search: %w", err)
	}
	return hits, nil
}

// SearchCrossModal embeds query text with SigLIP's text encoder and searches
// only image chunks (model_version = SigLIP). This enables cross-modal
// retrieval: "show me the architecture diagram for X" → find matching images.
func SearchCrossModal(ie *imgembed.ImageEmbedder, st *store.Store, query string, k int) ([]store.Hit, error) {
	// Embed query with SigLIP text encoder (NOT Nomic — different embedding space).
	vec, err := ie.EmbedText(query)
	if err != nil {
		return nil, fmt.Errorf("SigLIP text embed: %w", err)
	}

	// Search all chunks, filter by model_version (SigLIP image chunks only).
	all, err := st.GetAll("wiki-images")
	if err != nil {
		return nil, err
	}
	if k <= 0 {
		k = 10
	}
	hits := make([]store.Hit, 0, len(all))
	for _, c := range all {
		if len(c.Vector) != len(vec) {
			continue
		}
		// Only include chunks with SigLIP model_version.
		if c.ModelVersion != imgembed.ModelVersion {
			continue
		}
		score := cosineSim(vec, c.Vector)
		hits = append(hits, store.Hit{Chunk: c, Score: score})
	}
	return store.RankAndTruncate(hits, k), nil
}

// cosineSim computes cosine similarity between two vectors.
func cosineSim(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		x := float64(a[i])
		y := float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na < 1e-12 || nb < 1e-12 {
		return 0
	}
	return dot / (na * nb)
}
