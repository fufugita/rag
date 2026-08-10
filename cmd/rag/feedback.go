package main

import (
	"fmt"

	"github.com/spf13/cobra"

	"rag/internal/logbook"
)

func newFeedbackCmd() *cobra.Command {
	var (
		by     string
		useful string // tri-state: "" (unset) | "true" | "false"
	)
	cmd := &cobra.Command{
		Use:   "feedback <query_id> <relevant|irrelevant|partial>",
		Short: "Label a logged query (populates feedback + labelers in log.jsonl)",
		Long: `Label a query previously logged to ~/.local/share/rag/log.jsonl.
Populates the feedback + labelers fields (null in quiet until labeled).

  rag feedback <query_id> relevant --by operator
  rag feedback <query_id> --useful true        (D-11 shorthand)

Labels: relevant | irrelevant | partial (also useful | not-useful | wrong).
Idempotent: re-labeling by the same 'by' overwrites the prior label.`,
		Args: cobra.RangeArgs(1, 2),
		RunE: func(cmd *cobra.Command, args []string) error {
			queryID := args[0]
			label := ""
			if len(args) == 2 {
				label = args[1]
			}
			switch useful {
			case "true":
				label = string(logbook.FeedbackUseful)
			case "false":
				label = string(logbook.FeedbackNotUseful)
			}
			if label == "" {
				return cmd.Usage()
			}
			// Validate label.
			switch logbook.Feedback(label) {
			case logbook.FeedbackRelevant, logbook.FeedbackIrrelevant, logbook.FeedbackPartial,
				logbook.FeedbackUseful, logbook.FeedbackNotUseful, logbook.FeedbackWrong:
			default:
				return fmt.Errorf("invalid label %q (use relevant|irrelevant|partial|useful|not-useful|wrong)", label)
			}

			lb, err := logbook.Open("")
			if err != nil {
				return err
			}
			updated, err := lb.ApplyFeedback(queryID, logbook.Feedback(label), by)
			if err != nil {
				return err
			}
			fmt.Fprintf(cmd.OutOrStdout(), "labeled %s -> %s (by %s)\n", queryID, label, by)
			fmt.Fprintf(cmd.OutOrStdout(), "  query: %s\n", updated.Query)
			return nil
		},
	}
	cmd.Flags().StringVar(&by, "by", "operator", "labeler identity")
	cmd.Flags().StringVar(&useful, "useful", "", "shorthand: --useful true => useful, --useful false => not-useful (D-11)")
	return cmd
}
