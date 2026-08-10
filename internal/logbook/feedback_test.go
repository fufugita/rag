package logbook

import (
	"os"
	"path/filepath"
	"testing"
)

func TestApplyFeedback(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log.jsonl")
	lb, _ := Open(path)
	qid := NewQueryID()
	_ = lb.Append(Entry{
		TS: "2026-08-04T01:00:00.000Z", QueryID: qid, SessionID: "s1",
		Query: "test query", QueryNormalized: "test query", TopK: 5,
		Results:    []Result{{ChunkID: "c", SourcePath: "/p/a.md", Section: "", Score: 0.9, Rank: 1}},
		CalledFrom: CalledManual, DurationMS: 10, Phase: PhaseShadow,
		ModelVersion: "m", Feedback: nil, Labelers: nil,
	})

	// Apply feedback.
	updated, err := lb.ApplyFeedback(qid, FeedbackRelevant, "operator")
	if err != nil {
		t.Fatal(err)
	}
	if updated.Feedback != "relevant" {
		t.Errorf("feedback = %v, want relevant", updated.Feedback)
	}
	labelers, ok := updated.Labelers.([]Labeler)
	if !ok {
		t.Fatalf("labelers not []Labeler: %T", updated.Labelers)
	}
	if len(labelers) != 1 || labelers[0].Label != "relevant" || labelers[0].By != "operator" {
		t.Errorf("labelers = %+v", labelers)
	}

	// Idempotent overwrite by same 'by'.
	updated2, err := lb.ApplyFeedback(qid, FeedbackPartial, "operator")
	if err != nil {
		t.Fatal(err)
	}
	labelers2 := updated2.Labelers.([]Labeler)
	if len(labelers2) != 1 || labelers2[0].Label != "partial" {
		t.Errorf("after overwrite, labelers = %+v (want single partial)", labelers2)
	}

	// Different labeler appends.
	updated3, err := lb.ApplyFeedback(qid, FeedbackUseful, "agent-a")
	if err != nil {
		t.Fatal(err)
	}
	labelers3 := updated3.Labelers.([]Labeler)
	if len(labelers3) != 2 {
		t.Errorf("after second labeler, len = %d, want 2", len(labelers3))
	}

	// Unknown query_id errors.
	if _, err := lb.ApplyFeedback("nonexistent", FeedbackRelevant, "operator"); err == nil {
		t.Error("unknown query_id should error")
	}

	// File still valid JSONL after rewrites.
	data, _ := os.ReadFile(path)
	if len(data) == 0 {
		t.Fatal("log file empty after feedback")
	}
}
