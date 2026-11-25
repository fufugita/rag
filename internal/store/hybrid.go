package store

import (
	"fmt"
	"sort"
	"strings"
	"unicode"
)

// Hybrid retrieval: BM25 (via FTS5) fused with cosine similarity by
// Reciprocal Rank Fusion.
//
// Why RRF and not a weighted score sum: BM25 scores are unbounded and
// corpus-relative; cosine is [-1,1]. Adding them requires a normalisation
// someone has to tune, and the tuning is corpus-dependent. RRF throws the
// magnitudes away and combines ranks:  score(d) = Σ 1/(k + rank_i(d)).
// k=60 is the value from the original TREC work and is what everyone uses;
// it decides how fast a single very-high rank stops dominating.
//
// The two lists are built separately and independently. That matters: a
// document that is rank 1 lexically and rank 40 by cosine still surfaces,
// which is the exact case embeddings get wrong (verbatim identifiers).

// rrfK is the RRF constant. Higher = flatter contribution from top ranks.
const rrfK = 60

// SearchHybrid returns the top-k hits by fusing lexical (BM25) and vector
// (cosine) rankings. When queryText is empty it degrades to the existing
// vector-only Search, so callers can pass a query string unconditionally.
//
// Per-corpus weights apply after fusion, on the fused score, exactly as in
// Search — the trust model is unchanged by the retrieval mode.
func (s *Store) SearchHybrid(queryText string, queryVec []float32, k int, corpus []string, weights map[string]float64) ([]Hit, error) {
	if k <= 0 {
		k = 10
	}
	if strings.TrimSpace(queryText) == "" {
		return s.Search(queryVec, k, corpus, weights)
	}
	// Candidates per side. Widening the pool lets a document that is strong
	// on one side and weak on the other still contribute; k*5 with a floor of
	// 50 keeps the FTS query and the cosine pass cheap on a 24k corpus.
	pool := k * 5
	if pool < 50 {
		pool = 50
	}

	lexical, err := s.searchLexical(queryText, pool, corpus)
	if err != nil {
		// A malformed MATCH expression must not fail the whole query: the
		// vector path alone is a correct (if weaker) answer.
		lexical = nil
	}
	vector, err := s.Search(queryVec, pool, corpus, nil) // weights applied post-fusion
	if err != nil {
		return nil, err
	}

	fused := fuseRRF(lexical, vector)

	if k < len(fused) {
		fused = fused[:k]
	}
	if weights != nil {
		for i := range fused {
			if w, ok := weights[fused[i].Chunk.SourceCorpus]; ok {
				fused[i].Score *= w
			}
		}
		sort.SliceStable(fused, func(i, j int) bool {
			if fused[i].Score != fused[j].Score {
				return fused[i].Score > fused[j].Score
			}
			return fused[i].Chunk.ID < fused[j].Chunk.ID
		})
	}
	return fused, nil
}

// searchLexical runs an FTS5 MATCH and returns hits ordered by bm25().
func (s *Store) searchLexical(queryText string, limit int, corpus []string) ([]Hit, error) {
	match := toMatchExpr(queryText)
	if match == "" {
		return nil, nil
	}
	filter := ""
	args := []any{match}
	if len(corpus) > 0 && corpus[0] != "" && corpus[0] != "all" {
		filter = " AND c.source_corpus = ?"
		args = append(args, corpus[0])
	}
	args = append(args, limit)

	// bm25() returns a NEGATIVE score (better = more negative), so ORDER BY
	// bm25(chunks_fts) ascending is best-first. Negate it for the Hit.Score so
	// the rest of the code keeps "higher is better".
	rows, err := s.db.Query(`
SELECT c.id, c.source_path, c.section, c.chunk_index, c.chunk_total, c.text,
       c.sha256, c.mtime, c.model_version, c.frontmatter, c.linked_pages,
       c.code_block, c.code_lang, c.oversized, c.source_corpus,
       bm25(chunks_fts) AS rank_score
FROM chunks_fts f
JOIN chunks c ON c.rowid = f.rowid
WHERE chunks_fts MATCH ?`+filter+`
ORDER BY rank_score ASC, c.id ASC
LIMIT ?`, args...)
	if err != nil {
		return nil, fmt.Errorf("fts search: %w", err)
	}
	defer rows.Close()

	var out []Hit
	for rows.Next() {
		var c Chunk
		var cb, ov int
		var rankScore float64
		if err := rows.Scan(&c.ID, &c.SourcePath, &c.Section, &c.ChunkIndex, &c.ChunkTotal,
			&c.Text, &c.SHA256, &c.MTime, &c.ModelVersion, &c.Frontmatter, &c.LinkedPages,
			&cb, &c.CodeLang, &ov, &c.SourceCorpus, &rankScore); err != nil {
			return nil, err
		}
		c.CodeBlock = cb != 0
		c.Oversized = ov != 0
		out = append(out, Hit{Chunk: c, Score: -rankScore})
	}
	return out, rows.Err()
}

// toMatchExpr turns free text into an FTS5 query.
//
// Every term is ANDed and quoted, so user text can never be read as FTS
// syntax — an unquoted `-`, `*`, `:` or `NEAR(` is an error, and a stray
// double quote would let a query change its own shape. Quoting also makes
// identifiers like `IntentClaimTTL` literal, which is the whole reason this
// path exists.
//
// Terms shorter than two characters are dropped: unicode61 indexes them but
// they match almost everything and dilute bm25.
func toMatchExpr(text string) string {
	fields := strings.FieldsFunc(text, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r) && r != '_' && r != '-' && r != '.' && r != '/'
	})
	terms := make([]string, 0, len(fields))
	for _, f := range fields {
		f = strings.Trim(f, "-./")
		if len([]rune(f)) < 2 {
			continue
		}
		terms = append(terms, `"`+strings.ReplaceAll(f, `"`, `""`)+`"`)
		if len(terms) >= 16 { // bound the expression; long queries add noise
			break
		}
	}
	return strings.Join(terms, " AND ")
}

// fuseRRF merges two ranked lists by reciprocal rank. Ties break on chunk ID
// so the output is deterministic, matching Search's contract.
func fuseRRF(lists ...[]Hit) []Hit {
	type acc struct {
		hit   Hit
		score float64
	}
	seen := make(map[string]*acc)
	order := make([]string, 0, 64)

	for _, list := range lists {
		for rank, h := range list {
			a, ok := seen[h.Chunk.ID]
			if !ok {
				a = &acc{hit: h}
				seen[h.Chunk.ID] = a
				order = append(order, h.Chunk.ID)
			}
			a.score += 1.0 / float64(rrfK+rank+1)
			// Prefer the richer copy: the vector path fills Vector, the
			// lexical path does not; either is fine for output, but keeping
			// the one with a vector avoids surprising later callers.
			if len(a.hit.Chunk.Vector) == 0 && len(h.Chunk.Vector) > 0 {
				a.hit.Chunk.Vector = h.Chunk.Vector
			}
		}
	}

	out := make([]Hit, 0, len(seen))
	for _, id := range order {
		a := seen[id]
		a.hit.Score = a.score
		out = append(out, a.hit)
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].Chunk.ID < out[j].Chunk.ID
	})
	return out
}
// LexicalForTest exposes the lexical half for the retrieval probe. Not used
// by production code paths; SearchHybrid is the public entry point.
func LexicalForTest(s *Store, q string, k int) ([]Hit, error) {
	return s.searchLexical(q, k, nil)
}
