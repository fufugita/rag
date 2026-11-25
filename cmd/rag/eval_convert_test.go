package main

import (
	"testing"

	"rag/internal/store"
)

// --- T6-E2: the live conversion boundary (2026-10-13) ---
//
// store.Search now ranks score-desc/chunk-ID-asc BEFORE top-k truncation
// (store.RankAndTruncate). hitsToEvalResults must preserve that exact order
// and carry scores through to receipts. If either side changes its ordering
// contract, these fixtures fail.

// TestHitsToEvalResultsPreservesOrderAndScores: a store-ranked hit list (with
// an equal-score tie) must arrive at the eval boundary in identical order,
// with scores attached for receipts.
func TestHitsToEvalResultsPreservesOrderAndScores(t *testing.T) {
	hits := []store.Hit{
		{Chunk: store.Chunk{ID: "c01", SourcePath: "/p/1.md"}, Score: 0.98},
		{Chunk: store.Chunk{ID: "c02", SourcePath: "/p/2.md"}, Score: 0.95},
		{Chunk: store.Chunk{ID: "c03", SourcePath: "/p/3.md"}, Score: 0.95}, // tie with c02, ID asc
		{Chunk: store.Chunk{ID: "c04", SourcePath: "/p/4.md"}, Score: 0.90},
	}
	got := hitsToEvalResults(hits)
	wantIDs := []string{"c01", "c02", "c03", "c04"}
	for i, w := range wantIDs {
		if got[i].ChunkID != w {
			t.Fatalf("pos %d: got %s, want %s", i, got[i].ChunkID, w)
		}
	}
	if got[1].Score != 0.95 || got[2].Score != 0.95 {
		t.Fatalf("scores not carried: %v", got)
	}
}

// TestHitsToEvalResultsTieAtBoundary: a store.Search output where the
// rank-10 tie already resolved to chunk-ID asc must survive conversion
// unchanged — the conversion must not re-rank or drop the tie survivor.
// The conversion re-sorts (score desc, ID asc) defensively; on store-ranked
// input that re-sort is a no-op, which this fixture pins.
func TestHitsToEvalResultsTieAtBoundary(t *testing.T) {
	// Model actual store.Search output: strictly score-desc, and the k=10
	// tie already resolved to chunk-ID asc (c10 in, c11 out).
	hits := make([]store.Hit, 0, 10)
	for i := 1; i <= 9; i++ {
		hits = append(hits, store.Hit{
			Chunk: store.Chunk{ID: "c" + idTwo(i), SourcePath: "/p/x.md"},
			Score: 0.95 - float64(i)*0.01,
		})
	}
	hits = append(hits, store.Hit{Chunk: store.Chunk{ID: "c10", SourcePath: "/p/tie.md"}, Score: 0.80}) // tie survivor
	got := hitsToEvalResults(hits)
	if len(got) != 10 {
		t.Fatalf("conversion changed length: %d", len(got))
	}
	if got[9].ChunkID != "c10" {
		t.Fatalf("tie survivor changed: %s, want c10", got[9].ChunkID)
	}
	for i := 0; i < 9; i++ {
		if got[i].ChunkID != "c"+idTwo(i+1) {
			t.Fatalf("pos %d: got %s, want c%02d", i, got[i].ChunkID, i+1)
		}
	}
}

func idTwo(i int) string {
	if i < 10 {
		return []string{"01", "02", "03", "04", "05", "06", "07", "08", "09"}[i-1]
	}
	return "10"
}

// TestHitsToEvalResultsEmptyAndSingle: degenerate inputs pass through.
func TestHitsToEvalResultsEmptyAndSingle(t *testing.T) {
	if got := hitsToEvalResults(nil); len(got) != 0 {
		t.Fatalf("nil: got %d results", len(got))
	}
	if got := hitsToEvalResults([]store.Hit{{Chunk: store.Chunk{ID: "only", SourcePath: "/p/o.md"}, Score: 1}}); len(got) != 1 || got[0].ChunkID != "only" {
		t.Fatalf("single: %+v", got)
	}
}
