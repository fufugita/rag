package main

import (
	"fmt"
	"sort"
	"time"

	"github.com/spf13/cobra"

	"rag/internal/logbook"
)

func newDashboardCmd() *cobra.Command {
	var days int
	cmd := &cobra.Command{
		Use:   "dashboard",
		Short: "Aggregate log.jsonl into a daily quiet-mode dashboard",
		Long: `Aggregate ~/.local/share/rag/log.jsonl into a daily view:
queries asked per day, top retrieved sources, labelled vs unlabelled.
  --days N  show the last N days (default 7).`,
		RunE: func(cmd *cobra.Command, args []string) error {
			lb, err := logbook.Open("")
			if err != nil {
				return err
			}
			entries, err := lb.Entries()
			if err != nil {
				return err
			}
			if len(entries) == 0 {
				fmt.Fprintln(cmd.OutOrStdout(), "no queries logged yet — run `rag search \"...\"` first")
				return nil
			}

			cutoff := time.Now().UTC().AddDate(0, 0, -days)

			// Per-day buckets.
			type dayStats struct {
				queries  int
				labelled int
				sources  map[string]int
			}
			buckets := map[string]*dayStats{}
			var dayOrder []string
			for _, e := range entries {
				ts, err := time.Parse("2006-01-02T15:04:05.000Z", e.TS)
				if err != nil {
					continue
				}
				if ts.Before(cutoff) {
					continue
				}
				day := ts.Format("2006-01-02")
				ds, ok := buckets[day]
				if !ok {
					ds = &dayStats{sources: map[string]int{}}
					buckets[day] = ds
					dayOrder = append(dayOrder, day)
				}
				ds.queries++
				if e.Feedback != nil {
					ds.labelled++
				}
				for _, r := range e.Results {
					base := baseName(r.SourcePath)
					ds.sources[base]++
				}
			}
			sort.Sort(sort.Reverse(sort.StringSlice(dayOrder)))

			fmt.Fprintf(cmd.OutOrStdout(), "quiet dashboard (last %d days)\n", days)
			fmt.Fprintf(cmd.OutOrStdout(), "  %-12s %7s %9s  top retrieved sources\n", "day", "queries", "labelled")
			for _, day := range dayOrder {
				ds := buckets[day]
				// Top 3 sources by count.
				type sc struct {
					name string
					n    int
				}
				var srcs []sc
				for s, n := range ds.sources {
					srcs = append(srcs, sc{s, n})
				}
				sort.Slice(srcs, func(i, j int) bool { return srcs[i].n > srcs[j].n })
				top := ""
				for i, s := range srcs {
					if i >= 3 {
						break
					}
					top += fmt.Sprintf("%s(x%d) ", s.name, s.n)
				}
				fmt.Fprintf(cmd.OutOrStdout(), "  %-12s %7d %9d  %s\n", day, ds.queries, ds.labelled, top)
			}

			// Totals.
			var totalQ, totalLabelled int
			for _, ds := range buckets {
				totalQ += ds.queries
				totalLabelled += ds.labelled
			}
			fmt.Fprintf(cmd.OutOrStdout(), "\n  total queries: %d, labelled: %d (%.0f%%)\n",
				totalQ, totalLabelled, pct(totalLabelled, totalQ))
			return nil
		},
	}
	cmd.Flags().IntVar(&days, "days", 7, "number of days back to aggregate")
	return cmd
}

func pct(a, b int) float64 {
	if b == 0 {
		return 0
	}
	return 100 * float64(a) / float64(b)
}
