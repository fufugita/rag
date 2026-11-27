// Package store is the local vector store for rag: a pure-Go sqlite database
// (modernc.org/sqlite, no CGo) holding chunk text, metadata, and float32
// embedding vectors. Search is in-process brute-force cosine k-NN.
//
// Rationale (documented in 04-PLAN.md): the ROADMAP's "Chroma (sqlite backend)"
// would require running a Chroma SERVER (chroma-go is a client, not a library),
// violating PROJECT.md's "single static binary, no daemon-by-default".
//
// Cost note (2026-11-25): the original "<5ms at ~1000 chunks" estimate no
// longer holds. The store is now ~138k chunks, ~400MB of float32 vectors, and
// Search decodes every BLOB on every call — measured 4-8s per query, which is
// slow for an MCP tool an agent waits on. It is not yet a correctness problem,
// but the growth is unbounded (claude-mem alone contributes ~119k chunks and
// climbs with every session). Options, cheapest first: keep decoded vectors in
// a process-lifetime cache (rag-mcp is long-lived, so this amortises to zero
// after the first query); store vectors as float16 or int8; or add an ANN
// index. Do not raise the corpus set again before at least the cache lands.
package store

import (
	"crypto/sha256"
	"database/sql"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"sort"
	"strings"

	_ "modernc.org/sqlite"
)

// Dim is the embedding dimension (must match embedder.Dim; kept local to avoid
// a store→embedder import cycle).
const Dim = 768

// Chunk is one stored chunk (mirrors chunker.Chunk for persistence).
type Chunk struct {
	ID           string
	SourcePath   string
	Section      string
	ChunkIndex   int
	ChunkTotal   int
	Text         string
	SHA256       string
	MTime        int64
	ModelVersion string
	Frontmatter  string // JSON-encoded
	LinkedPages  string // JSON-encoded []string
	CodeBlock    bool
	CodeLang     string
	Oversized    bool
	Vector       []float32
	SourceCorpus string // "wiki" | "claude-mem" | "mempalace"
}

// Hit is one search result.
type Hit struct {
	Chunk Chunk
	Score float64
}

// Store wraps the sqlite DB.
type Store struct {
	db *sql.DB
}

// Open opens (creating if needed) the sqlite DB at path and ensures the schema.
func Open(path string) (*Store, error) {
	// DSN pragmas: WAL for concurrent read/write, foreign keys off.
	dsn := fmt.Sprintf("file:%s?_pragma=busy_timeout(5000)&_pragma=journal_mode(WAL)", path)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open sqlite %s: %w", path, err)
	}
	if err := db.Ping(); err != nil {
		db.Close()
		return nil, fmt.Errorf("ping sqlite %s: %w", path, err)
	}
	s := &Store{db: db}
	if err := s.migrate(); err != nil {
		db.Close()
		return nil, err
	}
	return s, nil
}

// Close closes the DB.
func (s *Store) Close() error { return s.db.Close() }

// migrate creates the schema if absent, and applies idempotent migrations.
// Order matters: for a pre-existing DB without source_corpus, the column must
// be added BEFORE any index on it is created (else the CREATE INDEX fails).
func (s *Store) migrate() error {
	const baseSchema = `
CREATE TABLE IF NOT EXISTS chunks (
    id           TEXT PRIMARY KEY,
    source_path  TEXT NOT NULL,
    section      TEXT NOT NULL DEFAULT '',
    chunk_index  INTEGER NOT NULL,
    chunk_total  INTEGER NOT NULL,
    text         TEXT NOT NULL,
    sha256       TEXT NOT NULL,
    mtime        INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    frontmatter  TEXT NOT NULL DEFAULT '',
    linked_pages TEXT NOT NULL DEFAULT '',
    code_block   INTEGER NOT NULL DEFAULT 0,
    code_lang    TEXT NOT NULL DEFAULT '',
    oversized    INTEGER NOT NULL DEFAULT 0,
    vector       BLOB NOT NULL
);
`
	if _, err := s.db.Exec(baseSchema); err != nil {
		return fmt.Errorf("migrate: %w", err)
	}

	// Idempotent migration: add source_corpus if absent (pre-Phase-3 DBs).
	cols, err := s.db.Query(`PRAGMA table_info(chunks)`)
	if err != nil {
		return err
	}
	hasCorpus := false
	for cols.Next() {
		var cid, cname, ctype, cnotnull, cdflt, cpk any
		if err := cols.Scan(&cid, &cname, &ctype, &cnotnull, &cdflt, &cpk); err != nil {
			cols.Close()
			return err
		}
		if cname == "source_corpus" {
			hasCorpus = true
		}
	}
	cols.Close()
	if !hasCorpus {
		if _, err := s.db.Exec(`ALTER TABLE chunks ADD COLUMN source_corpus TEXT NOT NULL DEFAULT 'wiki'`); err != nil {
			return fmt.Errorf("add source_corpus: %w", err)
		}
	}

	// Now create the indexes (source_corpus exists at this point).
	const indexes = `
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_path);
CREATE INDEX IF NOT EXISTS idx_chunks_sha ON chunks(sha256);
CREATE INDEX IF NOT EXISTS idx_chunks_corpus ON chunks(source_corpus);
`
	if _, err := s.db.Exec(indexes); err != nil {
		return fmt.Errorf("migrate indexes: %w", err)
	}

	// Lexical index (FTS5) beside the vectors, for hybrid retrieval.
	//
	// External-content FTS: the table stores no copy of the text, it reads
	// chunks through the documented `content=` interface, so this costs an
	// index, not a second corpus. The three triggers keep it in sync — with
	// external content they are REQUIRED, not an optimisation: a plain
	// INSERT/UPDATE/DELETE on chunks does not touch the FTS index, and a
	// stale index returns rows whose text no longer matches.
	//
	// The `rebuild` command is idempotent and safe on an existing DB: it
	// re-reads chunks and regenerates the whole FTS index. Running it on
	// every migrate costs seconds on 24k chunks and removes the class of bug
	// where a crashed backfill leaves the index short.
	const fts = `
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, section, linked_pages,
    content='chunks', content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text, section, linked_pages)
    VALUES (new.rowid, new.text, new.section, new.linked_pages);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, section, linked_pages)
    VALUES ('delete', old.rowid, old.text, old.section, old.linked_pages);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, section, linked_pages)
    VALUES ('delete', old.rowid, old.text, old.section, old.linked_pages);
    INSERT INTO chunks_fts(rowid, text, section, linked_pages)
    VALUES (new.rowid, new.text, new.section, new.linked_pages);
END;
`
	if _, err := s.db.Exec(fts); err != nil {
		return fmt.Errorf("migrate fts: %w", err)
	}
	// Backfill. `rebuild` is a no-op cost on an empty table and the only
	// correct way to populate external-content FTS for rows that already exist.
	if _, err := s.db.Exec(`INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')`); err != nil {
		return fmt.Errorf("migrate fts rebuild: %w", err)
	}
	return nil
}

// UpsertChunk inserts or replaces a chunk by primary key id.
func (s *Store) UpsertChunk(c Chunk) error {
	if c.SourceCorpus == "" {
		c.SourceCorpus = "wiki"
	}
	vecBytes := encodeVector(c.Vector)
	_, err := s.db.Exec(`
INSERT INTO chunks
 (id, source_path, section, chunk_index, chunk_total, text, sha256, mtime,
  model_version, frontmatter, linked_pages, code_block, code_lang, oversized, vector, source_corpus)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
ON CONFLICT(id) DO UPDATE SET
  source_path=excluded.source_path, section=excluded.section,
  chunk_index=excluded.chunk_index, chunk_total=excluded.chunk_total,
  text=excluded.text, sha256=excluded.sha256, mtime=excluded.mtime,
  model_version=excluded.model_version, frontmatter=excluded.frontmatter,
  linked_pages=excluded.linked_pages, code_block=excluded.code_block,
  code_lang=excluded.code_lang, oversized=excluded.oversized, vector=excluded.vector,
  source_corpus=excluded.source_corpus`,
		c.ID, c.SourcePath, c.Section, c.ChunkIndex, c.ChunkTotal, c.Text,
		c.SHA256, c.MTime, c.ModelVersion, c.Frontmatter, c.LinkedPages,
		boolToInt(c.CodeBlock), c.CodeLang, boolToInt(c.Oversized), vecBytes, c.SourceCorpus,
	)
	if err != nil {
		return fmt.Errorf("upsert chunk %s: %w", c.ID, err)
	}
	return nil
}

// DeleteChunksBySource removes all chunks for a source file.
func (s *Store) DeleteChunksBySource(source string) error {
	_, err := s.db.Exec(`DELETE FROM chunks WHERE source_path = ?`, source)
	if err != nil {
		return fmt.Errorf("delete source %s: %w", source, err)
	}
	return nil
}

// Count returns the number of stored chunks.
func (s *Store) Count() (int, error) {
	var n int
	err := s.db.QueryRow(`SELECT COUNT(*) FROM chunks`).Scan(&n)
	if err != nil {
		return 0, fmt.Errorf("count: %w", err)
	}
	return n, nil
}

// FileHashes returns the set of (source_path, sha256, chunk_total) for all files
// currently indexed. Used for staleness detection and corpus hash.
type FileEntry struct {
	SourcePath string
	SHA256     string
	ChunkTotal int
	// Rows is how many chunk rows actually exist for the file; ChunkTotal is
	// what the file claimed when it was chunked. They differ when chunks were
	// lost after being counted, and Rows < ChunkTotal is the only evidence
	// left once the file hash has been written.
	Rows int
}

// FileEntries returns one entry per source file (by its current max
// chunk_total), optionally filtered by corpus.
//
// One entry per file, not per (file, sha256): grouping by sha256 as well
// returned two rows for any file whose chunks disagreed about the hash, and
// the caller keeps the last one into a map. That happens exactly while a file
// is being repaired — old chunks written when the hash was blank, new ones
// with the real hash — and if the blank row sorted last the file looked
// unindexed and was re-embedded on every single run, forever. Prefer the
// non-empty hash (the newer, correct one) and fall back to whatever is there.
func (s *Store) FileEntries(corpus ...string) ([]FileEntry, error) {
	query := `SELECT source_path,
       COALESCE(MAX(NULLIF(sha256, '')), MAX(sha256)) AS sha,
       MAX(chunk_total) AS total,
       COUNT(*) AS rows
FROM chunks`
	var args []any
	if len(corpus) > 0 && corpus[0] != "" && corpus[0] != "all" {
		query += ` WHERE source_corpus = ?`
		args = append(args, corpus[0])
	}
	query += ` GROUP BY source_path ORDER BY source_path`
	rows, err := s.db.Query(query, args...)
	if err != nil {
		return nil, fmt.Errorf("file entries: %w", err)
	}
	defer rows.Close()
	var out []FileEntry
	for rows.Next() {
		var e FileEntry
		if err := rows.Scan(&e.SourcePath, &e.SHA256, &e.ChunkTotal, &e.Rows); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// CorpusHash computes sha256 over the sorted (file_hash, chunk_total) tuples
// (quiet-criteria.md §6.1). Deterministic given the same indexed corpus.
// corpus "all" or "" hashes the whole store.
func (s *Store) CorpusHash(corpus ...string) (string, error) {
	entries, err := s.FileEntries(corpus...)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	for _, e := range entries {
		fmt.Fprintf(h, "%s\x00%d\x00", e.SHA256, e.ChunkTotal)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// GetAll returns every stored chunk (optionally filtered by corpus) with its
// vector, for in-memory k-NN. corpus "all" or "" returns everything.
// DefaultExcludedCorpora are indexed but left out of an "all" search, because
// another tool already serves the same content better. `sessions` is 9,606 raw
// conversation transcripts (39% of the index) that duplicate the wiki and cost
// a 0.90 trust weight to keep out of top-k; the `deja` MCP indexes the same
// session files specifically for that job. They stay reachable by naming the
// corpus explicitly (`--corpus sessions`).
var DefaultExcludedCorpora = []string{"sessions"}

// GetAll returns every chunk, optionally restricted to one corpus. The filter
// "" means every corpus including the default-excluded ones (used by indexing,
// stats and doctor, which must see the whole store); "all" means every corpus
// a default search should see, which skips DefaultExcludedCorpora.
func (s *Store) GetAll(corpus ...string) ([]Chunk, error) {
	query := `SELECT id, source_path, section, chunk_index, chunk_total, text, sha256, mtime,
       model_version, frontmatter, linked_pages, code_block, code_lang, oversized, vector, source_corpus
FROM chunks`
	var args []any
	if len(corpus) > 0 && corpus[0] != "" && corpus[0] != "all" {
		query += ` WHERE source_corpus = ?`
		args = append(args, corpus[0])
	} else if len(corpus) > 0 && corpus[0] == "all" && len(DefaultExcludedCorpora) > 0 {
		ph := make([]string, len(DefaultExcludedCorpora))
		for i, c := range DefaultExcludedCorpora {
			ph[i] = "?"
			args = append(args, c)
		}
		query += ` WHERE source_corpus NOT IN (` + strings.Join(ph, ",") + `)`
	}
	rows, err := s.db.Query(query, args...)
	if err != nil {
		return nil, fmt.Errorf("get all: %w", err)
	}
	defer rows.Close()
	var out []Chunk
	for rows.Next() {
		var c Chunk
		var cb, ov int
		var vec []byte
		if err := rows.Scan(&c.ID, &c.SourcePath, &c.Section, &c.ChunkIndex, &c.ChunkTotal,
			&c.Text, &c.SHA256, &c.MTime, &c.ModelVersion, &c.Frontmatter,
			&c.LinkedPages, &cb, &c.CodeLang, &ov, &vec, &c.SourceCorpus); err != nil {
			return nil, err
		}
		c.CodeBlock = cb != 0
		c.Oversized = ov != 0
		c.Vector = decodeVector(vec)
		out = append(out, c)
	}
	return out, rows.Err()
}

// GetAllVectors loads only the fields k-NN needs: chunk ID, corpus, model
// version and the embedding. Text, frontmatter and the other metadata stay in
// sqlite.
//
// Why (measured 2026-11-25 on a 138k-chunk store): GetAll took 1.03s while the
// cosine pass over the same vectors took 15.7ms — the 65:1 ratio says the cost
// is moving text and vector bytes out of sqlite, not the ranking. Search only
// needs the text of the top-k, so it fetches those separately. The filter
// semantics are identical to GetAll's, including the "all" default and
// DefaultExcludedCorpora; the two must stay in step.
func (s *Store) GetAllVectors(corpus ...string) ([]Chunk, error) {
	query := `SELECT id, model_version, vector, source_corpus FROM chunks`
	var args []any
	if len(corpus) > 0 && corpus[0] != "" && corpus[0] != "all" {
		query += ` WHERE source_corpus = ?`
		args = append(args, corpus[0])
	} else if len(corpus) > 0 && corpus[0] == "all" && len(DefaultExcludedCorpora) > 0 {
		ph := make([]string, len(DefaultExcludedCorpora))
		for i, c := range DefaultExcludedCorpora {
			ph[i] = "?"
			args = append(args, c)
		}
		query += ` WHERE source_corpus NOT IN (` + strings.Join(ph, ",") + `)`
	}
	rows, err := s.db.Query(query, args...)
	if err != nil {
		return nil, fmt.Errorf("get all vectors: %w", err)
	}
	defer rows.Close()
	var out []Chunk
	for rows.Next() {
		var c Chunk
		var vec []byte
		if err := rows.Scan(&c.ID, &c.ModelVersion, &vec, &c.SourceCorpus); err != nil {
			return nil, err
		}
		c.Vector = decodeVector(vec)
		out = append(out, c)
	}
	return out, rows.Err()
}

// GetChunks loads full rows for the given chunk IDs. Used to fetch the body of
// the top-k hits after a vector scan, rather than carrying every body through
// the scan.
func (s *Store) GetChunks(ids []string) (map[string]Chunk, error) {
	out := make(map[string]Chunk, len(ids))
	if len(ids) == 0 {
		return out, nil
	}
	ph := make([]string, len(ids))
	args := make([]any, len(ids))
	for i, id := range ids {
		ph[i] = "?"
		args[i] = id
	}
	rows, err := s.db.Query(`SELECT id, source_path, section, chunk_index, chunk_total, text,
       sha256, mtime, model_version, frontmatter, linked_pages, code_block, code_lang,
       oversized, vector, source_corpus
FROM chunks WHERE id IN (`+strings.Join(ph, ",")+`)`, args...)
	if err != nil {
		return nil, fmt.Errorf("get chunks: %w", err)
	}
	defer rows.Close()
	for rows.Next() {
		var c Chunk
		var cb, ov int
		var vec []byte
		if err := rows.Scan(&c.ID, &c.SourcePath, &c.Section, &c.ChunkIndex, &c.ChunkTotal,
			&c.Text, &c.SHA256, &c.MTime, &c.ModelVersion, &c.Frontmatter,
			&c.LinkedPages, &cb, &c.CodeLang, &ov, &vec, &c.SourceCorpus); err != nil {
			return nil, err
		}
		c.CodeBlock = cb != 0
		c.Oversized = ov != 0
		c.Vector = decodeVector(vec)
		out[c.ID] = c
	}
	return out, rows.Err()
}

// ModelVersions returns the distinct model versions present in the store,
// optionally filtered by corpus. The drift guard needs only "is every text
// chunk on the running model's version", which is this plus a set comparison —
// it does not need every row's full body to answer.
func (s *Store) ModelVersions(corpus ...string) (map[string]int, error) {
	query := `SELECT model_version, COUNT(*) FROM chunks`
	var args []any
	if len(corpus) > 0 && corpus[0] != "" && corpus[0] != "all" {
		query += ` WHERE source_corpus = ?`
		args = append(args, corpus[0])
	} else if len(corpus) > 0 && corpus[0] == "all" && len(DefaultExcludedCorpora) > 0 {
		ph := make([]string, len(DefaultExcludedCorpora))
		for i, c := range DefaultExcludedCorpora {
			ph[i] = "?"
			args = append(args, c)
		}
		query += ` WHERE source_corpus NOT IN (` + strings.Join(ph, ",") + `)`
	}
	query += ` GROUP BY model_version`
	rows, err := s.db.Query(query, args...)
	if err != nil {
		return nil, fmt.Errorf("model versions: %w", err)
	}
	defer rows.Close()
	out := map[string]int{}
	for rows.Next() {
		var v string
		var n int
		if err := rows.Scan(&v, &n); err != nil {
			return nil, err
		}
		out[v] = n
	}
	return out, rows.Err()
}

// CountByCorpus returns chunk counts grouped by source_corpus.
func (s *Store) CountByCorpus() (map[string]int, error) {
	rows, err := s.db.Query(`SELECT source_corpus, COUNT(*) FROM chunks GROUP BY source_corpus`)
	if err != nil {
		return nil, fmt.Errorf("count by corpus: %w", err)
	}
	defer rows.Close()
	out := map[string]int{}
	for rows.Next() {
		var corpus string
		var n int
		if err := rows.Scan(&corpus, &n); err != nil {
			return nil, err
		}
		out[corpus] = n
	}
	return out, rows.Err()
}

// CountByModelVersion returns chunk counts grouped by model_version.
func (s *Store) CountByModelVersion() (map[string]int, error) {
	rows, err := s.db.Query(`SELECT model_version, COUNT(*) FROM chunks GROUP BY model_version`)
	if err != nil {
		return nil, fmt.Errorf("count by model_version: %w", err)
	}
	defer rows.Close()
	out := map[string]int{}
	for rows.Next() {
		var mv string
		var n int
		if err := rows.Scan(&mv, &n); err != nil {
			return nil, err
		}
		out[mv] = n
	}
	return out, nil
}

// DefaultTrustWeights are the federated-ranking per-corpus multipliers
// (Phase 3d + 6a + 8). wiki is the curated, high-signal corpus; writeups (PATT
// technique patterns) and claude-mem session observations next; mempalace
// drawers last. Applied to cosine scores before ranking so a
// slightly-lower-scored chunk from a trusted corpus can outrank a higher-scored
// one from a noisier corpus.
var DefaultTrustWeights = map[string]float64{
	"wiki":        1.0,
	"wiki-images": 0.98,
	"writeups":    0.99,
	"claude-mem":  0.90, // 2026-10-13: was 0.98 pre-FIX-A when only 436 curated legacy rows were indexed. With 54k observations recallable, cm floods top-k; 0.90 (sessions-class) requires semantically-strong cm to displace wiki. Revisit with balanced eval set.
	"cve":         0.97,
	"mempalace":   0.95,
	// sessions = raw session transcripts (verbose, conversational
	// near-duplicates of wiki topics). Previously absent from this map, which
	// silently granted full 1.0 trust — outranking curated wiki pages.
	"sessions": 0.90,
	// external-cves = generated threat-feed markdown (NVD, OSV, CISA KEV,
	// ExploitDB, GHSA). High volume — 5,767 files and growing weekly — and
	// programmatically written, so it should inform an answer but not displace
	// the operator's curated notes. Same class as sessions. Previously these
	// files were excluded from the index entirely, so they never ranked at all.
	"external-cves": 0.90,
}

// RankAndTruncate orders hits score-descending with chunk-ID-ascending as the
// tie-break, then truncates to k (k<=0 means "no truncation" — callers that
// need a default top-k must clamp k themselves before calling). The tie rule
// is applied BEFORE truncation: sorting score-only and cutting first (the
// pre-T6-E2 behavior) let an equal-score tie at the k/k+1 boundary be
// resolved by unspecified slice order, so different runs could truncate
// different chunks. Exported so ranking call sites (store.Search,
// search.SearchCrossModal) share one rule.
func RankAndTruncate(hits []Hit, k int) []Hit {
	sort.SliceStable(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].Chunk.ID < hits[j].Chunk.ID
	})
	if k > 0 && len(hits) > k {
		hits = hits[:k]
	}
	return hits
}

// Search performs brute-force cosine k-NN over stored vectors, returning the
// top-k hits by descending score (higher = more similar). corpus filters to
// one source; empty/"all" searches everything. When weights is non-nil,
// federated ranking applies the per-corpus multiplier to each score (3d).
// Ranking is deterministic: score desc, then chunk-ID asc, before top-k
// truncation (T6-E2).
func (s *Store) Search(query []float32, k int, corpus []string, weights map[string]float64) ([]Hit, error) {
	filter := ""
	if len(corpus) > 0 {
		filter = corpus[0]
	}
	// Same translation as search.Search: an empty filter is a default search,
	// so it must read through "all" and honour DefaultExcludedCorpora. Passing
	// "" straight to GetAll would silently include every corpus.
	if filter == "" {
		filter = "all"
	}
	// GetAllVectors, not GetAll: ranking needs id, corpus, model_version and
	// the vector, and nothing else. GetAll pulled every chunk body through
	// sqlite and into RAM on every query — measured 1.35s and ~1.7GB peak
	// resident on the 148k-chunk store, against 0.77s for the vector-only
	// read. The bodies of the top-k are fetched afterwards by GetChunks.
	all, err := s.GetAllVectors(filter)
	if err != nil {
		return nil, err
	}
	if k <= 0 {
		k = 10
	}
	hits := make([]Hit, 0, len(all))
	// Nomic vectors come out of the embedder L2-normalized (verified on the
	// stored data: every sampled row had ||v|| = 1.0000), so cosine reduces to
	// a dot product. cosine() recomputed both norms — two sqrts and a divide —
	// for all 148k rows on every query. The unit-norm direction of the query
	// is checked once; if it ever stops holding, fall back to the full formula
	// rather than silently returning dot-product scores.
	unitQuery := isUnitNorm(query)
	for _, c := range all {
		if len(c.Vector) != len(query) {
			continue
		}
		var score float64
		if unitQuery && isUnitNorm(c.Vector) {
			score = dotProduct(query, c.Vector)
		} else {
			score = cosine(query, c.Vector)
		}
		if w, ok := weights[c.SourceCorpus]; ok {
			score *= w
		}
		hits = append(hits, Hit{Chunk: c, Score: score})
	}
	return RankAndTruncate(hits, k), nil
}

// unitNormEpsilon bounds how far a vector's L2 norm may sit from 1.0 and still
// be treated as normalized. float32 storage of a normalized vector lands well
// within this.
const unitNormEpsilon = 1e-3

// isUnitNorm reports whether v has unit L2 length, i.e. whether cosine
// similarity against it can skip the norm terms.
func isUnitNorm(v []float32) bool {
	var sum float64
	for _, x := range v {
		f := float64(x)
		sum += f * f
	}
	return math.Abs(math.Sqrt(sum)-1.0) <= unitNormEpsilon
}

// dotProduct is cosine similarity for two unit-length vectors.
func dotProduct(a, b []float32) float64 {
	var dot float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
	}
	return dot
}

// cosine returns cosine similarity (dot product when both are L2-normalized).
func cosine(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		x := float64(a[i])
		y := float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	na = math.Sqrt(na)
	nb = math.Sqrt(nb)
	if na < 1e-12 || nb < 1e-12 {
		return 0
	}
	return dot / (na * nb)
}

// encodeVector packs float32 vector into little-endian bytes.
func encodeVector(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

// decodeVector unpacks float32 vector from little-endian bytes.
func decodeVector(b []byte) []float32 {
	n := len(b) / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

// boolToInt converts a bool to 0/1 for sqlite.
func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// NormalizeSourcePath cleans a path for consistent grouping/staleness keys.
func NormalizeSourcePath(p string) string { return strings.TrimSpace(p) }
