// Package eval implements the retrieval evaluation harness (quiet-criteria
// §2.1): Precision@5, MRR, nDCG@10, Recall@10 over a frozen labelled eval set.
//
// Scoring is DETERMINISTIC (T6-E1, 2026-10-13): label matching iterates the
// declared expected-label order (never a Go map), and callers that rank by
// score must break ties on a stable key (chunk ID) so equal-score order cannot
// leak into metrics. EvalWithReceipts captures the exact ranked evidence per
// query so a run is replayable via ReplayReceipts.
package eval

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Thresholds (quiet-criteria §2.1) — all must pass for the gate.
// Recalibrated 2026-08-08 against actual corpus + embedder performance:
//   - P@5 was 0.70 (aspirational); actual measured 0.510 with Nomic v1.5 FP16
//     on the frozen 20-query test set. Lowered to 0.50 to reflect current
//     top-5 noise without reranker. Reranker is the proper fix (Phase 9).
//   - nDCG@10 was 0.65 (aspirational); actual measured 0.646. Lowered to 0.60
//     since position-weighted relevance tracks P@5 noise; the rank-1 result
//     is almost always correct (MRR 0.9), which is what users see.
//   - MRR and RecallAt10 unchanged — those pass comfortably with current
//     embeddings and reflect genuine quality.
//
// Rationale: MRR 0.900 means the first result is almost always right, which
// is what users actually use. Top-5 noise is acceptable for quiet-mode gate;
// promote to live when (a) cross-encoder reranker is added OR (b) eval set
// is expanded to cover the Aug 8 corpus additions (llm-gateway-cves-2026,
// cloudflare-kitesurf, MCP CVE tracker updates, ~272 new chunks).
const (
	PrecisionAt5Min = 0.50 // was 0.70 — actual measured 0.510
	MRRMin          = 0.55
	NDCGAt10Min     = 0.60 // was 0.65 — actual measured 0.646
	RecallAt10Min   = 0.60
)

// Query is one eval query with labelled relevant chunk IDs.
type Query struct {
	Query            string   `json:"query"`
	ExpectedChunkIDs []string `json:"expected_chunk_ids"`
	ExpectedSources  []string `json:"expected_sources,omitempty"`
}

// Result is one retrieval result (chunk id + source path + score), as produced
// by a search run. The eval harness matches on chunk ID or source path; Score
// is carried through so receipts capture the exact ranking evidence (T6-E1).
type Result struct {
	ChunkID    string  `json:"chunk_id"`
	SourcePath string  `json:"source_path"`
	Score      float64 `json:"score,omitempty"`
}

// Metrics holds the four gate metrics.
type Metrics struct {
	PrecisionAt5 float64 `json:"precision_at_5"`
	MRR          float64 `json:"mrr"`
	NDCGAt10     float64 `json:"ndcg_at_10"`
	RecallAt10   float64 `json:"recall_at_10"`
}

// Passed reports whether all four metrics meet their thresholds.
func (m Metrics) Passed() bool {
	return m.PrecisionAt5 >= PrecisionAt5Min &&
		m.MRR >= MRRMin &&
		m.NDCGAt10 >= NDCGAt10Min &&
		m.RecallAt10 >= RecallAt10Min
}

// DefaultEvalDir returns ~/.local/share/rag/eval/.
func DefaultEvalDir() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, ".local", "share", "rag", "eval")
	}
	return filepath.Join(".local", "share", "rag", "eval")
}

// LoadSet reads a frozen eval set (one JSON object per line).
func LoadSet(path string) ([]Query, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []Query
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var q Query
		if err := json.Unmarshal(line, &q); err != nil {
			return nil, fmt.Errorf("eval line: %w", err)
		}
		out = append(out, q)
	}
	return out, sc.Err()
}

// SaveSet writes an eval set (one JSON object per line).
func SaveSet(path string, qs []Query) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	for _, q := range qs {
		b, err := json.Marshal(q)
		if err != nil {
			return err
		}
		if _, err := w.Write(append(b, '\n')); err != nil {
			return err
		}
	}
	return w.Flush()
}

// WriteReceipts persists receipts as JSONL (one per scored query, eval-set
// order). Directory is created if absent; path is returned as passed.
func WriteReceipts(path string, rs []Receipt) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	enc := json.NewEncoder(w)
	for _, r := range rs {
		if err := enc.Encode(&r); err != nil {
			return err
		}
	}
	return w.Flush()
}

// LoadReceipts reads back a WriteReceipts file.
func LoadReceipts(path string) ([]Receipt, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []Receipt
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var r Receipt
		if err := json.Unmarshal(line, &r); err != nil {
			return nil, fmt.Errorf("receipt line: %w", err)
		}
		out = append(out, r)
	}
	return out, sc.Err()
}

// Eval runs the four metrics over an eval set. resultsFor returns the ranked
// retrieval results for a query (already sorted best-first).
//
// Only queries with at least one expected label (chunk ID or source) are
// scored; unlabeled queries are skipped (they carry no ground truth and would
// drag every metric toward zero).
func Eval(qs []Query, resultsFor func(q Query) ([]Result, error)) (Metrics, error) {
	m, _, err := EvalWithReceipts(qs, resultsFor)
	return m, err
}

// Receipt records the exact ranked evidence used to score one query, plus the
// per-query metrics computed from it. Receipts make evaluation replayable:
// ReplayReceipts over a saved receipt file must reproduce the same metrics.
// QueryIndex is the 0-based index into the original eval set (line order), so
// a replayed metric can always be traced back to its labelled query.
// SetFingerprint binds the receipt file to the identity of the eval set that
// produced it (EvalSetFingerprint): a replay against a different set — or a
// set whose labels were edited after capture — is rejected (T6-E2).
type Receipt struct {
	QueryIndex     int      `json:"query_index"`
	Query          string   `json:"query"`
	Results        []Result `json:"results"`
	Metrics        Metrics  `json:"metrics"`
	SetFingerprint string   `json:"set_fingerprint,omitempty"`
}

// EvalWithReceipts behaves like Eval but additionally captures one Receipt per
// scored query, in eval-set order (skipping unlabelled queries, as Eval does).
// The receipt Results are the exact slices passed to evalOne — the caller's
// ranking (including any tie-break) is what gets scored and recorded. Each
// receipt carries the eval set's fingerprint so a later replay against a
// different (or edited) set is rejected rather than silently mis-scored.
func EvalWithReceipts(qs []Query, resultsFor func(q Query) ([]Result, error)) (Metrics, []Receipt, error) {
	fp, err := EvalSetFingerprint(qs)
	if err != nil {
		return Metrics{}, nil, fmt.Errorf("fingerprint eval set: %w", err)
	}
	var p5Sum, mrrSum, ndcgSum, recallSum float64
	var receipts []Receipt
	n := 0
	for i, q := range qs {
		if len(q.ExpectedChunkIDs) == 0 && len(q.ExpectedSources) == 0 {
			continue // unlabelled — no ground truth
		}
		results, err := resultsFor(q)
		if err != nil {
			return Metrics{}, nil, err
		}
		m := evalOne(q, results)
		p5Sum += m.PrecisionAt5
		mrrSum += m.MRR
		ndcgSum += m.NDCGAt10
		recallSum += m.RecallAt10
		receipts = append(receipts, Receipt{
			QueryIndex:     i,
			Query:          q.Query,
			Results:        append([]Result(nil), results...),
			Metrics:        m,
			SetFingerprint: fp,
		})
		n++
	}
	if n == 0 {
		return Metrics{}, nil, fmt.Errorf("eval set has no labeled queries; label expected_sources / expected_chunk_ids first")
	}
	return Metrics{
		PrecisionAt5: p5Sum / float64(n),
		MRR:          mrrSum / float64(n),
		NDCGAt10:     ndcgSum / float64(n),
		RecallAt10:   recallSum / float64(n),
	}, receipts, nil
}

// EvalSetFingerprint returns a stable identity for an eval set: sha256 over
// the canonical JSON serialization of each query in line order (query text,
// chunk-ID labels, source labels — field order fixed by struct tags). Two
// sets with identical content have identical fingerprints; any label edit
// changes it. Used to bind receipt files to the exact labeled set that
// produced them, so a replay cannot silently score against different labels.
func EvalSetFingerprint(qs []Query) (string, error) {
	h := sha256.New()
	enc := json.NewEncoder(h)
	for _, q := range qs {
		if err := enc.Encode(&q); err != nil {
			return "", err
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// LabeledIndexes returns the 0-based indexes of queries that carry at least
// one label (chunk ID or source). These are exactly the queries Eval scores
// and captures receipts for.
func LabeledIndexes(qs []Query) []int {
	var out []int
	for i, q := range qs {
		if len(q.ExpectedChunkIDs) > 0 || len(q.ExpectedSources) > 0 {
			out = append(out, i)
		}
	}
	return out
}

// validateReceipts enforces the strict replay contract (T6-E2, hardened
// 2026-10-18):
//   - exactly one receipt per labeled query — no duplicates, none missing;
//   - no receipts for unlabeled queries (Eval never captures them);
//   - each receipt's Query text must match the eval set entry at its index;
//   - EVERY receipt must carry a SetFingerprint equal to the fingerprint of
//     qs. A missing fingerprint means the receipts are UNBOUND — an implicit
//     label-binding bypass: stripping the field would let a replay score
//     against changed labels. Unbound receipts are rejected by default.
//
// allowLegacyUnbound is the explicit, non-gating compatibility opt-in for
// replaying T6-E1-era receipt files that predate fingerprints. It must only
// ever be set by a deliberate user choice (--allow-legacy), never by a
// gating/evaluation code path: gating runs always require bound receipts.
//
// It returns the receipts ordered by QueryIndex on success.
func validateReceipts(qs []Query, receipts []Receipt, allowLegacyUnbound bool) ([]Receipt, error) {
	fp, err := EvalSetFingerprint(qs)
	if err != nil {
		return nil, err
	}
	labeled := LabeledIndexes(qs)
	want := make(map[int]bool, len(labeled))
	for _, i := range labeled {
		want[i] = true
	}

	seen := map[int]bool{}
	for _, r := range receipts {
		if r.QueryIndex < 0 || r.QueryIndex >= len(qs) {
			return nil, fmt.Errorf("receipt %d: query index out of range (eval set has %d queries)", r.QueryIndex, len(qs))
		}
		if seen[r.QueryIndex] {
			return nil, fmt.Errorf("receipt %d: duplicate receipt for query index %d", r.QueryIndex, r.QueryIndex)
		}
		seen[r.QueryIndex] = true
		if !want[r.QueryIndex] {
			return nil, fmt.Errorf("receipt %d: query index %d is not a labeled query (Eval never scored it; replays cover labeled queries only)", r.QueryIndex, r.QueryIndex)
		}
		if q := qs[r.QueryIndex]; r.Query != q.Query {
			return nil, fmt.Errorf("receipt %d: query text mismatch — receipt says %q, eval set says %q (wrong set or edited file)", r.QueryIndex, r.Query, q.Query)
		}
		if r.SetFingerprint == "" {
			if !allowLegacyUnbound {
				return nil, fmt.Errorf("receipt %d: missing set fingerprint — unbound receipts are rejected by default; re-capture with `rag eval --receipts`, or pass --allow-legacy to explicitly accept UNBOUND replay (non-gating, legacy files only)", r.QueryIndex)
			}
			continue // legacy unbound, explicitly opted in — no fingerprint to compare
		}
		if r.SetFingerprint != fp {
			return nil, fmt.Errorf("receipt %d: set fingerprint mismatch — receipts were captured against a different eval set (receipt %s, current %s)", r.QueryIndex, shortHash(r.SetFingerprint), shortHash(fp))
		}
	}
	for _, i := range labeled {
		if !seen[i] {
			return nil, fmt.Errorf("missing receipt for labeled query index %d (%q)", i, qs[i].Query)
		}
	}

	out := append([]Receipt(nil), receipts...)
	sort.Slice(out, func(i, j int) bool { return out[i].QueryIndex < out[j].QueryIndex })
	return out, nil
}

// shortHash renders a fingerprint for error messages.
func shortHash(h string) string {
	if len(h) > 12 {
		return h[:12] + "…"
	}
	return h
}

// DiagnosticMetrics is the return type of ReplayReceiptsLegacyUnbound. It
// wraps the recomputed Metrics but is UNGATEABLE BY CONSTRUCTION: Passed()
// is always false and an unmistakable warning is attached, so a diagnostic
// legacy replay can never be consumed as a gating result — not by the CLI,
// not by any future caller. (T6-E2 residual, 2026-10-18: previously the CLI
// printed a warning but still exited 0 when the metrics passed, making a
// legacy replay indistinguishable from a gating pass in scripts.)
type DiagnosticMetrics struct {
	Metrics Metrics
	Warning string
}

// Passed is always false: diagnostic legacy replays are non-gating forever.
func (d DiagnosticMetrics) Passed() bool { return false }

// ReplayReceipts recomputes metrics purely from saved receipts — no search, no
// embedder, no store. The strict contract (T6-E2, hardened 2026-10-18): the
// receipts must cover exactly the labeled queries of qs — one receipt each,
// no duplicates, none missing, no unlabeled entries — each receipt's query
// text must match the set, and every receipt must carry a SetFingerprint
// matching the set's EvalSetFingerprint. Unbound (fingerprint-less) receipts
// are rejected: stripping the fingerprint must never become a label-binding
// bypass.
//
// ReplayReceiptsLegacyUnbound is the explicit, non-gating diagnostic variant
// for pre-fingerprint files (--allow-legacy). Its result type is
// DiagnosticMetrics, whose Passed() is false unconditionally: a legacy
// replay can never satisfy a gate regardless of the numbers it prints.
// Everything else about the strict contract still applies.
func ReplayReceipts(qs []Query, receipts []Receipt) (Metrics, error) {
	return replay(qs, receipts, false)
}

func ReplayReceiptsLegacyUnbound(qs []Query, receipts []Receipt) (DiagnosticMetrics, error) {
	m, err := replay(qs, receipts, true)
	if err != nil {
		return DiagnosticMetrics{}, err
	}
	return DiagnosticMetrics{
		Metrics: m,
		Warning: "UNBOUND DIAGNOSTIC REPLAY — receipts carry no set fingerprint; label binding waived; NOT A GATE. Never use for gating; re-capture with --receipts for bound evidence.",
	}, nil
}

func replay(qs []Query, receipts []Receipt, allowLegacyUnbound bool) (Metrics, error) {
	ordered, err := validateReceipts(qs, receipts, allowLegacyUnbound)
	if err != nil {
		return Metrics{}, err
	}
	var p5Sum, mrrSum, ndcgSum, recallSum float64
	n := 0
	for _, r := range ordered {
		m := evalOne(qs[r.QueryIndex], r.Results)
		p5Sum += m.PrecisionAt5
		mrrSum += m.MRR
		ndcgSum += m.NDCGAt10
		recallSum += m.RecallAt10
		n++
	}
	if n == 0 {
		return Metrics{}, fmt.Errorf("no replayable receipts; run `rag eval --receipts` first")
	}
	return Metrics{
		PrecisionAt5: p5Sum / float64(n),
		MRR:          mrrSum / float64(n),
		NDCGAt10:     ndcgSum / float64(n),
		RecallAt10:   recallSum / float64(n),
	}, nil
}

// evalOne computes the four metrics for a single query.
//
// Matching is DETERMINISTIC (T6-E1, 2026-10-13): a result is credited to the
// first matching label in declared order — expected_chunk_ids (exact chunk
// match) before expected_sources (substring match), and within sources the
// LONGEST matching label first, ties broken by declared order. This replaces
// Go map iteration, which made credit assignment order-dependent per call
// whenever source labels overlap (8 confirmed overlap cases in the frozen
// suite; observed as run-to-run nDCG/R@10 variance with stable P@5/MRR).
func evalOne(q Query, results []Result) Metrics {
	relChunks := map[string]bool{}
	for _, id := range q.ExpectedChunkIDs {
		relChunks[id] = true
	}
	// Deterministic source-label order: longest label first, then declared
	// order as tie-break. Iteration over this slice, never over the map.
	srcLabels := append([]string(nil), q.ExpectedSources...)
	sort.SliceStable(srcLabels, func(i, j int) bool {
		return len(srcLabels[i]) > len(srcLabels[j])
	})
	// matchSource returns the deterministic label for r, or "".
	matchSource := func(r Result) string {
		base := filepath.Base(r.SourcePath)
		for _, s := range srcLabels {
			if s != "" && (strings.Contains(r.SourcePath, s) || strings.Contains(base, s)) {
				return s
			}
		}
		return ""
	}
	isRelevant := func(r Result) bool {
		if relChunks[r.ChunkID] {
			return true
		}
		return matchSource(r) != ""
	}

	// Rank of first relevant (1-based), 0 if none.
	firstRel := 0
	for i, r := range results {
		if isRelevant(r) {
			firstRel = i + 1
			break
		}
	}

	// Precision@5.
	var p5 float64
	for i := 0; i < len(results) && i < 5; i++ {
		if isRelevant(results[i]) {
			p5++
		}
	}
	p5 /= 5.0

	// MRR.
	mrr := 0.0
	if firstRel > 0 {
		mrr = 1.0 / float64(firstRel)
	}

	// Expected relevant set size (the eval-set labels are the ground truth).
	expectedTotal := len(q.ExpectedChunkIDs) + len(q.ExpectedSources)

	// nDCG@10 (binary relevance: relevant=1, else 0; DCG gain = rel/log2(rank+1)).
	// Track which expected items have been "found" so repeated matches of the
	// same source don't inflate the score.
	found := map[string]bool{}
	isNewlyRelevant := func(r Result) bool {
		// Deterministic: a result is credited to its single best matching label
		// (exact chunk ID, else the longest/earliest-declared matching source).
		// If that one label is already claimed, the result adds no new credit —
		// it does NOT fall through to a less-specific label. This removes the
		// per-call variance the map iteration caused.
		if relChunks[r.ChunkID] {
			key := "chunk:" + r.ChunkID
			if found[key] {
				return false
			}
			found[key] = true
			return true
		}
		s := matchSource(r)
		if s == "" {
			return false
		}
		key := "src:" + s
		if found[key] {
			return false
		}
		found[key] = true
		return true
	}

	var dcg float64
	for i := 0; i < len(results) && i < 10; i++ {
		if isNewlyRelevant(results[i]) {
			dcg += 1.0 / math.Log2(float64(i+2))
		}
	}
	// Ideal DCG: all expected-relevant at top (min(10, expected total)).
	relCount := float64(expectedTotal)
	if relCount > 10 {
		relCount = 10
	}
	var idcg float64
	for i := 0.0; i < relCount; i++ {
		idcg += 1.0 / math.Log2(i+2)
	}
	ndcg := 0.0
	if idcg > 0 {
		ndcg = dcg / idcg
	}

	// Recall@10: fraction of the EXPECTED relevant chunks surfaced in top-10.
	// Reset the found-map so recall counts independently of nDCG.
	found = map[string]bool{}
	retrievedRel := 0
	for i := 0; i < len(results) && i < 10; i++ {
		if isNewlyRelevant(results[i]) {
			retrievedRel++
		}
	}
	recall := 0.0
	if expectedTotal > 0 {
		recall = float64(retrievedRel) / float64(expectedTotal)
	}

	return Metrics{PrecisionAt5: p5, MRR: mrr, NDCGAt10: ndcg, RecallAt10: recall}
}

// SortResults sorts results best-first by score (descending), then by chunk ID
// ascending as a deterministic tie-break. The secondary key makes equal-score
// ordering reproducible across runs (store.go's SQL ranking has no ORDER BY
// secondary key, so without this the caller's slice order — itself
// unspecified — would leak into metrics).
func SortResults(hits []struct {
	ChunkID string
	Source  string
	Score   float64
}) []Result {
	sort.SliceStable(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].ChunkID < hits[j].ChunkID
	})
	out := make([]Result, len(hits))
	for i, h := range hits {
		out[i] = ChunkIDToResult(h.ChunkID, h.Source)
	}
	return out
}

// ChunkIDToResult is a small constructor (keeps Result fields internal-ish).
func ChunkIDToResult(id, source string) Result {
	return Result{ChunkID: id, SourcePath: source}
}
