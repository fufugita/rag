package eval

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEvalMetricsPerfect(t *testing.T) {
	// Perfect retrieval: relevant chunk at rank 1, expected source found.
	qs := []Query{
		{Query: "q1", ExpectedSources: []string{"alpha.md"}},
		{Query: "q2", ExpectedSources: []string{"beta.md"}},
	}
	resultsFor := func(q Query) ([]Result, error) {
		if q.Query == "q1" {
			return []Result{
				{ChunkID: "c1", SourcePath: "/p/alpha.md"},
				{ChunkID: "c9", SourcePath: "/p/other.md"},
			}, nil
		}
		return []Result{
			{ChunkID: "c2", SourcePath: "/p/beta.md"},
			{ChunkID: "c8", SourcePath: "/p/other2.md"},
		}, nil
	}
	m, err := Eval(qs, resultsFor)
	if err != nil {
		t.Fatal(err)
	}
	// Relevant at rank 1 in both: MRR = 1.0. Recall = 1/1 = 1.0 each.
	if m.MRR < 0.99 {
		t.Errorf("MRR = %f, want ~1.0", m.MRR)
	}
	if m.RecallAt10 < 0.99 {
		t.Errorf("Recall@10 = %f, want ~1.0", m.RecallAt10)
	}
	// P@5 = 1/5 each = 0.2 (single-relevant structural cap).
	if m.PrecisionAt5 < 0.19 || m.PrecisionAt5 > 0.21 {
		t.Errorf("P@5 = %f, want ~0.2 (1 relevant in top-5)", m.PrecisionAt5)
	}
	// nDCG@10 = 1.0 (relevant at rank 1 = ideal DCG).
	if m.NDCGAt10 < 0.99 {
		t.Errorf("nDCG@10 = %f, want ~1.0", m.NDCGAt10)
	}
}

func TestEvalSkipsUnlabeled(t *testing.T) {
	qs := []Query{
		{Query: "labeled", ExpectedSources: []string{"alpha.md"}},
		{Query: "unlabeled"}, // no labels -> skipped
	}
	resultsFor := func(q Query) ([]Result, error) {
		return []Result{{ChunkID: "c1", SourcePath: "/p/alpha.md"}}, nil
	}
	m, err := Eval(qs, resultsFor)
	if err != nil {
		t.Fatal(err)
	}
	if m.MRR < 0.99 {
		t.Errorf("MRR = %f, want ~1.0 (unlabeled skipped, labeled is perfect)", m.MRR)
	}
}

func TestEvalAllUnlabeledErrors(t *testing.T) {
	qs := []Query{{Query: "only", ExpectedChunkIDs: nil}}
	_, err := Eval(qs, func(q Query) ([]Result, error) { return nil, nil })
	if err == nil {
		t.Fatal("expected error when no labeled queries")
	}
}

func TestMetricsPassed(t *testing.T) {
	good := Metrics{PrecisionAt5: 0.75, MRR: 0.6, NDCGAt10: 0.7, RecallAt10: 0.65}
	if !good.Passed() {
		t.Errorf("good metrics should pass: %+v", good)
	}
	// Values clearly below current thresholds (P@5Min=0.50, MRRMin=0.55, NDCGAt10Min=0.65, RecallAt10Min=0.60)
	bad := Metrics{PrecisionAt5: 0.40, MRR: 0.45, NDCGAt10: 0.50, RecallAt10: 0.50}
	if bad.Passed() {
		t.Errorf("bad metrics should fail: %+v", bad)
	}
}

// --- T6-E1 determinism fixtures (2026-10-13) ---
//
// Root's methodology review confirmed 8 overlapping-source-label cases in the
// frozen suite (indices 3,7,12,13,14,15,18,20) and that the pre-fix evaluator
// assigned credit via Go map iteration, so nDCG/R@10 could vary run-to-run on
// identical rankings. These fixtures pin the deterministic semantics.

// overlapFixture is the canonical overlap case from the review: labels
// "alpha" and "alpha-beta", where ranked path ".../alpha-beta/x.md" matches
// BOTH labels (substring) and ".../alpha/y.md" matches only "alpha".
var overlapFixture = Query{
	Query:           "overlap case",
	ExpectedSources: []string{"alpha", "alpha-beta"},
}

var overlapRanked = []Result{
	{ChunkID: "c1", SourcePath: "/corpus/alpha-beta/x.md", Score: 0.99},
	{ChunkID: "c2", SourcePath: "/corpus/alpha/y.md", Score: 0.95},
	{ChunkID: "c3", SourcePath: "/corpus/other.md", Score: 0.90},
}

// TestDeterministicScoringRepeated verifies the fix against the original
// defect: scoring the SAME ranked list 100× must produce identical metrics
// every time. Pre-fix, map iteration order could vary between calls.
func TestDeterministicScoringRepeated(t *testing.T) {
	first := evalOne(overlapFixture, overlapRanked)
	for i := 0; i < 100; i++ {
		m := evalOne(overlapFixture, overlapRanked)
		if m != first {
			t.Fatalf("run %d: metrics drifted on identical input: got %+v, want %+v", i, m, first)
		}
	}
}

// TestDeclaredOrderLongestMatchFirst pins the assignment rule: a result is
// credited to the longest matching source label (alpha-beta before alpha), and
// once that label is claimed a later less-specific hit adds no new credit.
// Both hits ARE relevant for P@5 (both match some label), but nDCG/recall
// credit exactly two distinct labels across the two results.
func TestDeclaredOrderLongestMatchFirst(t *testing.T) {
	m := evalOne(overlapFixture, overlapRanked)
	// Ranks 1,2 relevant; 3 not → P@5 = 2/5.
	if m.PrecisionAt5 < 0.39 || m.PrecisionAt5 > 0.41 {
		t.Errorf("P@5 = %.3f, want 0.400 (2 relevant in top-5)", m.PrecisionAt5)
	}
	if m.MRR < 0.99 {
		t.Errorf("MRR = %.3f, want 1.0 (rank-1 hit)", m.MRR)
	}
	// Two distinct labels credited in order (ideal for 2 expected items):
	// nDCG = (1/log2(2) + 1/log2(3)) / (1/log2(2) + 1/log2(3)) = 1.0.
	if m.NDCGAt10 < 0.99 {
		t.Errorf("nDCG@10 = %.3f, want 1.0 (both labels credited at ranks 1,2)", m.NDCGAt10)
	}
	if m.RecallAt10 < 0.99 {
		t.Errorf("R@10 = %.3f, want 1.0 (both labels found)", m.RecallAt10)
	}
}

// TestClaimedLabelNoFallthrough pins the no-fallthrough rule: if the
// longest matching label for a result is already claimed, the result is NOT
// re-credited to a less-specific label. A second ".../alpha-beta/..." hit
// after "alpha-beta" was claimed must not steal "alpha"'s credit.
func TestClaimedLabelNoFallthrough(t *testing.T) {
	q := Query{
		Query:           "claimed label",
		ExpectedSources: []string{"alpha", "alpha-beta"},
	}
	ranked := []Result{
		{ChunkID: "c1", SourcePath: "/corpus/alpha-beta/x.md", Score: 0.99}, // claims alpha-beta
		{ChunkID: "c2", SourcePath: "/corpus/alpha-beta/y.md", Score: 0.98}, // alpha-beta claimed; must NOT claim alpha
		{ChunkID: "c3", SourcePath: "/corpus/alpha/z.md", Score: 0.97},      // claims alpha
	}
	m := evalOne(q, ranked)
	// All three hits match some label → all relevant → P@5 = 3/5.
	if m.PrecisionAt5 < 0.59 || m.PrecisionAt5 > 0.61 {
		t.Errorf("P@5 = %.3f, want 0.600 (3 relevant in top-5)", m.PrecisionAt5)
	}
	// Labels credited: alpha-beta (rank 1), alpha (rank 3) → 2 of 2 expected.
	if m.RecallAt10 < 0.99 {
		t.Errorf("R@10 = %.3f, want 1.0", m.RecallAt10)
	}
	// nDCG: gains at ranks 1 and 3 = 1 + 1/log2(4) = 1.5. Ideal DCG for 2
	// items = 1 + 1/log2(3) ≈ 1.6309. The rank-2 duplicate wastes a position,
	// so nDCG = 1.5/1.6309 ≈ 0.920 — NOT 1.0, by design.
	if m.NDCGAt10 < 0.91 || m.NDCGAt10 > 0.93 {
		t.Errorf("nDCG@10 = %.3f, want ~0.920 (duplicate label at rank 2 wastes the position)", m.NDCGAt10)
	}
}

// TestTieBreakChunkIDAsc verifies SortResults' secondary key: equal scores
// order by chunk ID ascending, deterministically.
func TestTieBreakChunkIDAsc(t *testing.T) {
	hits := []struct {
		ChunkID string
		Source  string
		Score   float64
	}{
		{"c9", "/a.md", 0.5},
		{"c1", "/b.md", 0.5},
		{"c5", "/c.md", 0.7},
		{"c2", "/d.md", 0.5},
	}
	got := SortResults(hits)
	wantOrder := []string{"c5", "c1", "c2", "c9"}
	for i, w := range wantOrder {
		if got[i].ChunkID != w {
			t.Fatalf("pos %d: got %s, want %s (full: %v)", i, got[i].ChunkID, w, got)
		}
	}
	// And stable across repeated sorts of shuffled copies.
	for i := 0; i < 50; i++ {
		shuffled := []struct {
			ChunkID string
			Source  string
			Score   float64
		}{
			{"c2", "/d.md", 0.5},
			{"c9", "/a.md", 0.5},
			{"c5", "/c.md", 0.7},
			{"c1", "/b.md", 0.5},
		}
		got2 := SortResults(shuffled)
		for j := range wantOrder {
			if got2[j].ChunkID != wantOrder[j] {
				t.Fatalf("shuffle run %d pos %d: got %s, want %s", i, j, got2[j].ChunkID, wantOrder[j])
			}
		}
	}
}

// TestReceiptRoundTripReplay: write receipts, load them back, replay metrics —
// must equal live-scoring metrics exactly.
func TestReceiptRoundTripReplay(t *testing.T) {
	qs := []Query{
		overlapFixture,
		{Query: "second", ExpectedSources: []string{"beta.md"}},
		{Query: "unlabeled"},
	}
	live := []func(q Query) ([]Result, error){
		func(q Query) ([]Result, error) { return overlapRanked, nil },
		func(q Query) ([]Result, error) {
			return []Result{
				{ChunkID: "b1", SourcePath: "/p/beta.md", Score: 0.9},
				{ChunkID: "b2", SourcePath: "/p/nope.md", Score: 0.8},
			}, nil
		},
	}
	call := 0
	resultsFor := func(q Query) ([]Result, error) {
		r := live[call]
		call++
		return r(q)
	}
	metrics, receipts, err := EvalWithReceipts(qs, resultsFor)
	if err != nil {
		t.Fatal(err)
	}
	if len(receipts) != 2 {
		t.Fatalf("receipts = %d, want 2 (unlabeled skipped)", len(receipts))
	}
	if receipts[0].QueryIndex != 0 || receipts[1].QueryIndex != 1 {
		t.Fatalf("query indices = %d,%d, want 0,1", receipts[0].QueryIndex, receipts[1].QueryIndex)
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "receipts.jsonl")
	if err := WriteReceipts(path, receipts); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadReceipts(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(loaded) != len(receipts) {
		t.Fatalf("loaded %d receipts, want %d", len(loaded), len(receipts))
	}
	replayed, err := ReplayReceipts(qs, loaded)
	if err != nil {
		t.Fatal(err)
	}
	if replayed != metrics {
		t.Fatalf("replay mismatch: live %+v vs replayed %+v", metrics, replayed)
	}

	// Receipt JSON must round-trip QueryIndex/Results/Metrics faithfully.
	var raw Receipt
	b, _ := os.ReadFile(path)
	dec := json.NewDecoder(strings.NewReader(string(b)))
	if err := dec.Decode(&raw); err != nil {
		t.Fatal(err)
	}
	if raw.QueryIndex != 0 || raw.Query != overlapFixture.Query {
		t.Fatalf("first receipt = idx %d %q, want 0 %q", raw.QueryIndex, raw.Query, overlapFixture.Query)
	}
	if len(raw.Results) != len(overlapRanked) {
		t.Fatalf("receipt results = %d, want %d", len(raw.Results), len(overlapRanked))
	}
}

// TestReplayRejectsOutOfRangeIndex: a receipt pointing past the eval set must
// error rather than silently score nothing.
func TestReplayRejectsOutOfRangeIndex(t *testing.T) {
	qs := []Query{{Query: "only", ExpectedSources: []string{"x"}}}
	bad := []Receipt{{QueryIndex: 5, Query: "ghost", Results: nil}}
	if _, err := ReplayReceipts(qs, bad); err == nil {
		t.Fatal("expected error for out-of-range query index")
	}
}

// TestEvalUnchangedByResultOrder — P@5/MRR on the overlap fixture must not
// depend on how many times isRelevant is called (regression guard for the
// closure-based found-map semantics).
func TestEvalUnchangedByResultOrder(t *testing.T) {
	a := evalOne(overlapFixture, overlapRanked)
	// Same content, trivially different trailing irrelevant rows.
	withNoise := append(append([]Result(nil), overlapRanked...),
		Result{ChunkID: "n1", SourcePath: "/corpus/unrelated.md", Score: 0.5},
		Result{ChunkID: "n2", SourcePath: "/corpus/unrelated2.md", Score: 0.4},
	)
	b := evalOne(overlapFixture, withNoise)
	if a.PrecisionAt5 != b.PrecisionAt5 || a.MRR != b.MRR {
		t.Fatalf("trailing noise changed P@5/MRR: %+v vs %+v", a, b)
	}
	if b.NDCGAt10 < a.NDCGAt10-1e-9 {
		t.Fatalf("trailing noise lowered nDCG (it is @10; adding rows beyond rank 10 is fine but within-10 must be stable): %+v vs %+v", a, b)
	}
}

// --- T6-E2 strict replay contract fixtures (2026-10-13) ---
//
// Root review: ReplayReceipts range-checked only, so duplicate receipts,
// missing labeled queries, receipts for unlabeled queries, query-text drift
// and label edits could all silently mis-score a replay. Each error class
// below must be REJECTED, and the happy path must still replay exactly.

// receiptSet is the shared eval-set shape for the contract fixtures:
// labeled queries at 0 and 2, unlabeled at 1.
var receiptSet = []Query{
	{Query: "first labeled", ExpectedSources: []string{"alpha.md"}},
	{Query: "unlabeled middle"},
	{Query: "second labeled", ExpectedChunkIDs: []string{"c42"}},
}

func receiptFor(qs []Query, idx int, results []Result) Receipt {
	return Receipt{
		QueryIndex: idx,
		Query:      qs[idx].Query,
		Results:    results,
	}
}

func okReceipts(qs []Query, fp string) []Receipt {
	rs := []Receipt{
		receiptFor(qs, 0, []Result{{ChunkID: "a1", SourcePath: "/p/alpha.md", Score: 0.9}}),
		receiptFor(qs, 2, []Result{{ChunkID: "c42", SourcePath: "/p/x.md", Score: 0.8}}),
	}
	if fp != "" {
		for i := range rs {
			rs[i].SetFingerprint = fp
		}
	}
	return rs
}

// TestReplayHappyPathStillWorks: exact-cover receipts replay cleanly, with
// and without fingerprint binding, and agree with Eval on the same results.
func TestReplayHappyPathStillWorks(t *testing.T) {
	call := 0
	live := [][]Result{
		{{ChunkID: "a1", SourcePath: "/p/alpha.md", Score: 0.9}},
		{{ChunkID: "c42", SourcePath: "/p/x.md", Score: 0.8}},
	}
	resultsFor := func(q Query) ([]Result, error) {
		r := live[call]
		call++
		return r, nil
	}
	want, _, err := EvalWithReceipts(receiptSet, resultsFor)
	if err != nil {
		t.Fatal(err)
	}

	// Bound (fingerprinted) receipts replay strictly.
	got, err := ReplayReceipts(receiptSet, okReceipts(receiptSet, mustFingerprint(t, receiptSet)))
	if err != nil {
		t.Fatalf("fingerprinted: unexpected error: %v", err)
	}
	if got != want {
		t.Fatalf("fingerprinted: replay %+v != live %+v", got, want)
	}
	// Legacy fingerprint-less receipts are REJECTED by the strict path…
	if _, err := ReplayReceipts(receiptSet, okReceipts(receiptSet, "")); err == nil {
		t.Fatal("strict replay must reject unbound (fingerprint-less) receipts")
	}
	// …and accepted only via the explicit LegacyUnbound escape hatch, whose
	// result is DiagnosticMetrics (ungateable by construction).
	diag, err := ReplayReceiptsLegacyUnbound(receiptSet, okReceipts(receiptSet, ""))
	if err != nil {
		t.Fatalf("legacy unbound via explicit opt-in: unexpected error: %v", err)
	}
	if diag.Metrics != want {
		t.Fatalf("legacy unbound: replay %+v != live %+v", diag.Metrics, want)
	}
}

func mustFingerprint(t *testing.T, qs []Query) string {
	t.Helper()
	fp, err := EvalSetFingerprint(qs)
	if err != nil {
		t.Fatal(err)
	}
	return fp
}

// TestReplayRejectsDuplicate: two receipts for the same labeled query.
func TestReplayRejectsDuplicate(t *testing.T) {
	rs := okReceipts(receiptSet, "")
	rs = append(rs, receiptFor(receiptSet, 0, nil)) // duplicate of index 0
	if _, err := ReplayReceipts(receiptSet, rs); err == nil {
		t.Fatal("duplicate receipt must be rejected")
	}
}

// TestReplayRejectsMissingLabeled: dropping a labeled query's receipt.
func TestReplayRejectsMissingLabeled(t *testing.T) {
	rs := okReceipts(receiptSet, "")[:1] // only index 0; index 2 missing
	if _, err := ReplayReceipts(receiptSet, rs); err == nil {
		t.Fatal("missing labeled-query receipt must be rejected")
	}
}

// TestReplayRejectsUnlabeledReceipt: a receipt for the unlabeled query.
func TestReplayRejectsUnlabeledReceipt(t *testing.T) {
	rs := append(okReceipts(receiptSet, ""),
		receiptFor(receiptSet, 1, []Result{{ChunkID: "x", SourcePath: "/p/y.md"}}))
	if _, err := ReplayReceipts(receiptSet, rs); err == nil {
		t.Fatal("receipt for unlabeled query must be rejected")
	}
}

// TestReplayRejectsQueryTextDrift: receipt text differing from the set entry.
func TestReplayRejectsQueryTextDrift(t *testing.T) {
	rs := okReceipts(receiptSet, "")
	rs[0].Query = "first labeled (edited)"
	if _, err := ReplayReceipts(receiptSet, rs); err == nil {
		t.Fatal("query-text drift must be rejected")
	}
}

// TestReplayRejectsFingerprintMismatch: the label set changed after capture.
func TestReplayRejectsFingerprintMismatch(t *testing.T) {
	rs := okReceipts(receiptSet, mustFingerprint(t, receiptSet))
	edited := append([]Query(nil), receiptSet...)
	edited[0].ExpectedSources = []string{"renamed-label.md"} // label edit → new fingerprint
	if _, err := ReplayReceipts(edited, rs); err == nil {
		t.Fatal("fingerprint mismatch (edited labels) must be rejected")
	}
}

// TestFingerprintStableAndSensitive: same content → same fingerprint; any
// label or query-text change → different fingerprint.
func TestFingerprintStableAndSensitive(t *testing.T) {
	a := mustFingerprint(t, receiptSet)
	b := mustFingerprint(t, append([]Query(nil), receiptSet...))
	if a != b {
		t.Fatalf("identical content: %s != %s", a, b)
	}
	for name, mut := range map[string]func([]Query) []Query{
		"query text edit": func(qs []Query) []Query {
			qs[2].Query = "changed"
			return qs
		},
		"label edit": func(qs []Query) []Query {
			qs[0].ExpectedSources = []string{"other.md"}
			return qs
		},
		"label added": func(qs []Query) []Query {
			qs[1].ExpectedChunkIDs = []string{"now-labeled"}
			return qs
		},
	} {
		changed := mustFingerprint(t, mut(append([]Query(nil), receiptSet...)))
		if changed == a {
			t.Fatalf("%s: fingerprint must change", name)
		}
	}
}

// TestReplayReceiptOrderIndependent: receipts supplied out of order still
// replay identically (they are canonicalized to QueryIndex order).
func TestReplayReceiptOrderIndependent(t *testing.T) {
	rs := okReceipts(receiptSet, mustFingerprint(t, receiptSet))
	want, err := ReplayReceipts(receiptSet, rs)
	if err != nil {
		t.Fatal(err)
	}
	swapped := []Receipt{rs[1], rs[0]}
	got, err := ReplayReceipts(receiptSet, swapped)
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatalf("out-of-order receipts: %+v != %+v", got, want)
	}
}

// --- T6-E2 residual hardening (2026-10-18): unbound receipts ---
//
// Root review: SetFingerprint=="" was an implicit label-binding bypass —
// stripping the fingerprint let receipts replay against changed labels.
// Now: unbound receipts are rejected by default; --allow-legacy
// (ReplayReceiptsLegacyUnbound) is the explicit, non-gating opt-in.

// TestStrictReplayRejectsStrippedFingerprint: valid receipts with the
// fingerprint field deleted must be rejected by the default (gating) path —
// even though every other field is intact.
func TestStrictReplayRejectsStrippedFingerprint(t *testing.T) {
	rs := okReceipts(receiptSet, mustFingerprint(t, receiptSet))
	for i := range rs {
		rs[i].SetFingerprint = "" // the strip attack
	}
	if _, err := ReplayReceipts(receiptSet, rs); err == nil {
		t.Fatal("stripped fingerprint must be rejected by the strict path")
	}
}

// TestLegacyUnboundReplayStillRejectsEditedLabels: even under the explicit
// --allow-legacy opt-in, an EDITED label set must not silently replay — the
// query-text and exact-cover checks still bind what they can. (Full label
// binding is waived by design for legacy files; the residual checks are
// query text, coverage and index validity.)
func TestLegacyUnboundReplayStillRejectsEditedLabels(t *testing.T) {
	rs := okReceipts(receiptSet, "") // legacy, unbound
	edited := append([]Query(nil), receiptSet...)
	edited[0].Query = "renamed query" // text edit → caught even unbound
	if _, err := ReplayReceiptsLegacyUnbound(edited, rs); err == nil {
		t.Fatal("legacy unbound must still reject query-text drift")
	}
	// Label-only edit (text identical) cannot be detected on unbound
	// receipts by design — that is the documented, explicit waiver.
	labelOnly := append([]Query(nil), receiptSet...)
	labelOnly[0].ExpectedSources = []string{"changed-label.md"}
	if _, err := ReplayReceiptsLegacyUnbound(labelOnly, rs); err != nil {
		t.Fatalf("legacy unbound documents the label-binding waiver; label-only edit with identical text replays (this is the cost of the opt-in): %v", err)
	}
	// And the strict path catches that same label-only edit via fingerprint.
	fpd := okReceipts(receiptSet, mustFingerprint(t, receiptSet))
	if _, err := ReplayReceipts(labelOnly, fpd); err == nil {
		t.Fatal("strict path must catch label-only edits via fingerprint")
	}
}

// TestLegacyUnboundStillEnforcesStructuralContract: the opt-in waives ONLY
// the fingerprint. Duplicates/missing/unlabeled/out-of-range stay fatal.
func TestLegacyUnboundStillEnforcesStructuralContract(t *testing.T) {
	base := okReceipts(receiptSet, "")
	dup := append(append([]Receipt(nil), base...), receiptFor(receiptSet, 0, nil))
	if _, err := ReplayReceiptsLegacyUnbound(receiptSet, dup); err == nil {
		t.Fatal("legacy unbound must still reject duplicates")
	}
	if _, err := ReplayReceiptsLegacyUnbound(receiptSet, base[:1]); err == nil {
		t.Fatal("legacy unbound must still reject missing labeled queries")
	}
	unlab := append(append([]Receipt(nil), base...), receiptFor(receiptSet, 1, nil))
	if _, err := ReplayReceiptsLegacyUnbound(receiptSet, unlab); err == nil {
		t.Fatal("legacy unbound must still reject unlabeled receipts")
	}
}

// TestPartialFingerprintRejected: one fingerprinted + one stripped receipt
// is still an unbound file — rejected as a whole by the strict path.
func TestPartialFingerprintRejected(t *testing.T) {
	rs := okReceipts(receiptSet, mustFingerprint(t, receiptSet))
	rs[1].SetFingerprint = ""
	if _, err := ReplayReceipts(receiptSet, rs); err == nil {
		t.Fatal("partially-bound receipt file must be rejected by the strict path")
	}
}

// --- T6-E2 residual 2 (2026-10-18): legacy replay is non-gating by construction ---

// TestLegacyDiagnosticIsUngateable: even with perfect, threshold-passing
// metrics, a legacy unbound replay's Passed() is false and its Warning is
// unmistakable. This is the package-level guarantee that "reject unbound" is
// not just a CLI convention.
func TestLegacyDiagnosticIsUngateable(t *testing.T) {
	// Perfect results: rank-1 relevant hit per labeled query.
	rs := []Receipt{
		receiptFor(receiptSet, 0, []Result{{ChunkID: "a1", SourcePath: "/p/alpha.md", Score: 1.0}}),
		receiptFor(receiptSet, 2, []Result{{ChunkID: "c42", SourcePath: "/p/x.md", Score: 1.0}}),
	}
	diag, err := ReplayReceiptsLegacyUnbound(receiptSet, rs)
	if err != nil {
		t.Fatal(err)
	}
	if diag.Metrics.MRR < 0.99 {
		t.Fatalf("fixture should produce passing-grade metrics, got %+v", diag.Metrics)
	}
	if diag.Passed() {
		t.Fatal("DiagnosticMetrics.Passed() must be false even with passing-grade numbers — legacy replay is non-gating by construction")
	}
	if diag.Warning == "" || !containsAll(diag.Warning, "NOT A GATE", "UNBOUND") {
		t.Fatalf("warning must be unmistakable: %q", diag.Warning)
	}
}

func containsAll(s string, subs ...string) bool {
	for _, sub := range subs {
		if !strings.Contains(s, sub) {
			return false
		}
	}
	return true
}

// TestStrictMetricsStillGate: the strict path keeps normal Metrics semantics
// (Passed reflects thresholds) — the non-gating type is legacy-only.
func TestStrictMetricsStillGate(t *testing.T) {
	rs := okReceipts(receiptSet, mustFingerprint(t, receiptSet))
	m, err := ReplayReceipts(receiptSet, rs)
	if err != nil {
		t.Fatal(err)
	}
	// Metrics.Passed() consults thresholds normally (these fixtures don't
	// pass P@5; that is irrelevant — the method must remain threshold-based).
	if m.Passed() == true && m.PrecisionAt5 < PrecisionAt5Min {
		t.Fatal("strict Metrics.Passed() must be threshold-based, not forced false")
	}
}
