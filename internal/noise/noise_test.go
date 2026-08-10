package noise

import (
	"testing"

	"rag/internal/logbook"
)

func TestNoiseScore(t *testing.T) {
	cases := []struct {
		name     string
		feedback any
		score    float64
		n        int
	}{
		{"relevant", "relevant", 1.0, 1},
		{"useful", "useful", 1.0, 1},
		{"irrelevant", "irrelevant", 0.0, 1},
		{"not-useful", "not-useful", 0.0, 1},
		{"wrong", "wrong", 0.0, 1},
		{"partial", "partial", 0.5, 1},
		{"nil-feedback", nil, 0.0, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e := logbook.Entry{QueryID: "q1", Feedback: tc.feedback}
			score, n := NoiseScore(e)
			if score != tc.score || n != tc.n {
				t.Errorf("NoiseScore(%v) = (%v,%d), want (%v,%d)", tc.feedback, score, n, tc.score, tc.n)
			}
		})
	}
}

func TestIsNoisy(t *testing.T) {
	if !IsNoisy(0.0) {
		t.Error("0.0 (all dismissed) should be noisy")
	}
	if IsNoisy(1.0) {
		t.Error("1.0 (all useful) should not be noisy")
	}
	if !IsNoisy(0.4) {
		t.Error("0.4 (majority dismissed) should be noisy")
	}
	if IsNoisy(0.6) {
		t.Error("0.6 (majority useful) should not be noisy")
	}
}

func TestNoisyQueryRate(t *testing.T) {
	entries := []logbook.Entry{
		{QueryID: "q1", Feedback: "relevant"},   // not noisy
		{QueryID: "q2", Feedback: "irrelevant"}, // noisy
		{QueryID: "q3", Feedback: "useful"},     // not noisy
		{QueryID: "q4", Feedback: nil},          // unlabelled, skipped
	}
	noisy, labelled, rate := NoisyQueryRate(entries)
	if noisy != 1 {
		t.Errorf("noisy = %d, want 1", noisy)
	}
	if labelled != 3 {
		t.Errorf("labelled = %d, want 3", labelled)
	}
	if rate != 1.0/3.0 {
		t.Errorf("rate = %f, want %f", rate, 1.0/3.0)
	}
}

func TestNoisyQueryRateEmpty(t *testing.T) {
	noisy, labelled, rate := NoisyQueryRate(nil)
	if noisy != 0 || labelled != 0 || rate != 0 {
		t.Errorf("empty: (%d,%d,%f), want (0,0,0)", noisy, labelled, rate)
	}
}
