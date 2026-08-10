package eval

import (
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
