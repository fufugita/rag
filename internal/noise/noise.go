// Package noise implements Phase 7 noise control: tracking how often the
// operator dismisses a query's retrievals, computing a per-query "noise score",
// and flagging noisy queries so the RAG can tune when it auto-flags.
//
// The principle (PROJECT.md "noise control"): the RAG should surface what to
// think about, not spam irrelevant retrievals. A query whose results the
// operator consistently dismisses (feedback=irrelevant) is "noisy" — the
// system should flag less or explain why it's surfacing those results.
package noise

import (
	"rag/internal/logbook"
)

// Threshold: a query is "noisy" when the majority of its operator feedback is
// dismissal (irrelevant). 0.5 = half the results were dismissed.
const NoisyThreshold = 0.5

// NoiseScore computes a query's noise score from its log entry feedback.
// Returns:
//   - score: 1.0 = all results useful (low noise), 0.0 = all dismissed (high
//     noise). Only counts results with feedback.
//   - n: number of scored results (0 if the query has no feedback — unknown).
//
// A query with no feedback is UNKNOWN (not scored); callers should treat n==0
// as "no signal yet" (quiet-criteria §7.1 needs ≥50 labelled queries).
func NoiseScore(e logbook.Entry) (score float64, n int) {
	if e.Feedback == nil {
		return 0, 0
	}
	switch logbook.Feedback(e.Feedback.(string)) {
	case logbook.FeedbackRelevant, logbook.FeedbackUseful:
		return 1.0, 1
	case logbook.FeedbackIrrelevant, logbook.FeedbackNotUseful, logbook.FeedbackWrong:
		return 0.0, 1
	case logbook.FeedbackPartial:
		return 0.5, 1
	default:
		return 0, 0
	}
}

// IsNoisy reports whether a score represents a noisy query (majority dismissed).
func IsNoisy(score float64) bool {
	return score < NoisyThreshold
}

// NoisyQueryRate computes the fraction of labelled queries that are noisy.
// Returns (noisy, labelled, rate). labelled=0 → rate 0.
func NoisyQueryRate(entries []logbook.Entry) (noisy, labelled int, rate float64) {
	for _, e := range entries {
		score, n := NoiseScore(e)
		if n == 0 {
			continue
		}
		labelled++
		if IsNoisy(score) {
			noisy++
		}
	}
	if labelled > 0 {
		rate = float64(noisy) / float64(labelled)
	}
	return noisy, labelled, rate
}
