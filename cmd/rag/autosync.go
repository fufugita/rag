package main

import (
	"fmt"

	"github.com/spf13/cobra"

	"rag/internal/logbook"
)

// newAutosyncCmd implements automatic labeling of logged queries based on
// retrieval quality heuristics. This replaces manual `rag feedback` calls
// for the operator — the system labels its own queries.
//
// Heuristics (conservative — favors precision over recall):
//   - Top-1 score >= 0.75 → "relevant" (strong match)
//   - Top-1 score >= 0.65 → "partial" (likely relevant but not certain)
//   - Top-1 score < 0.40  → "irrelevant" (clearly off-target)
//   - Top-1 score 0.40-0.65 → unlabeled (ambiguous, skip)
//
// Only labels queries that have no feedback yet (idempotent — won't overwrite
// existing labels, including prior autosync labels).
func newAutosyncCmd() *cobra.Command {
	var (
		dryRun   bool
		minScore float64
		by       string
	)
	cmd := &cobra.Command{
		Use:   "autosync",
		Short: "Auto-label unlabelled queries based on retrieval heuristics",
		Long: `Auto-label unlabelled logged queries using score-based heuristics.
This closes the feedback loop without manual labeling — the system evaluates
its own retrieval quality.

  rag autosync              label all unlabelled queries
  rag autosync --dry-run    show what would be labeled, don't write

Heuristics:
  top-1 score >= 0.75  → relevant (strong match)
  top-1 score >= 0.65  → partial (likely relevant)
  top-1 score < 0.40   → irrelevant (clearly off-target)
  0.40-0.65            → skipped (ambiguous)

Only labels queries with null feedback (won't overwrite existing labels).`,
		RunE: func(cmd *cobra.Command, args []string) error {
			lb, err := logbook.Open("")
			if err != nil {
				return fmt.Errorf("open logbook: %w", err)
			}

			entries, err := lb.Entries()
			if err != nil {
				return fmt.Errorf("read entries: %w", err)
			}

			var labeled, skipped, alreadyLabeled int
			for _, e := range entries {
				// Skip if already labeled (feedback is non-nil and non-empty).
				if e.Feedback != nil {
					if s, ok := e.Feedback.(string); ok && s != "" {
						alreadyLabeled++
						continue
					}
				}
				// Skip if no results.
				if len(e.Results) == 0 {
					skipped++
					continue
				}

				topScore := e.Results[0].Score
				label := autoLabel(topScore, minScore)

				if label == "" {
					skipped++
					if dryRun {
						fmt.Fprintf(cmd.OutOrStdout(), "  SKIP  %s  score=%.3f (ambiguous)\n",
							shortID(e.QueryID), topScore)
					}
					continue
				}

				if dryRun {
					fmt.Fprintf(cmd.OutOrStdout(), "  LABEL %s  %-11s  score=%.3f  q=%s\n",
						shortID(e.QueryID), label, topScore, truncate(e.Query, 50))
					labeled++
					continue
				}

				_, err := lb.ApplyFeedback(e.QueryID, logbook.Feedback(label), by)
				if err != nil {
					fmt.Fprintf(cmd.ErrOrStderr(), "WARN: label %s: %v\n", e.QueryID, err)
					skipped++
					continue
				}
				labeled++
			}

			fmt.Fprintf(cmd.OutOrStdout(), "\nautosync complete\n")
			fmt.Fprintf(cmd.OutOrStdout(), "  labeled      : %d\n", labeled)
			fmt.Fprintf(cmd.OutOrStdout(), "  skipped      : %d (ambiguous or no results)\n", skipped)
			fmt.Fprintf(cmd.OutOrStdout(), "  already      : %d (had prior labels)\n", alreadyLabeled)
			if dryRun {
				fmt.Fprintf(cmd.OutOrStdout(), "  (dry-run — no changes written)\n")
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&dryRun, "dry-run", false, "show what would be labeled without writing")
	cmd.Flags().Float64Var(&minScore, "min-score", 0.75, "minimum top-1 score for 'relevant' label")
	cmd.Flags().StringVar(&by, "by", "autosync", "labeler identity for auto-labels")
	return cmd
}

// autoLabel decides a feedback label based on the top-1 retrieval score.
func autoLabel(topScore, minRelevantScore float64) string {
	switch {
	case topScore >= minRelevantScore:
		return "relevant"
	case topScore >= 0.65:
		return "partial"
	case topScore < 0.40:
		return "irrelevant"
	default:
		return "" // 0.40-0.65: ambiguous, skip
	}
}

// shortID returns the first 10 chars of a query ID for display.
func shortID(id string) string {
	if len(id) <= 10 {
		return id
	}
	return id[:10]
}
