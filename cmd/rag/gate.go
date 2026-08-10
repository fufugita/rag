package main

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/spf13/cobra"

	"rag/internal/logbook"
	"rag/internal/phase"
)

// newGateCmd shows gate readiness for the current and next phase transition.
// Checks every threshold from quiet-criteria §7 and reports PASS/FAIL
// with concrete numbers and a human-readable progress bar.
func newGateCmd() *cobra.Command {
	var jsonOut bool
	cmd := &cobra.Command{
		Use:   "gate",
		Short: "Check gate readiness for phase promotion",
		Long: `Shows the current phase, the next target phase, and every gate
threshold with PASS/FAIL status and progress bars.

  rag gate              human-readable gate check
  rag gate --json       machine-readable JSON output

Gate thresholds come from quiet-criteria §7 (quiet→dev→test→live).`,
		RunE: func(cmd *cobra.Command, args []string) error {
			// Current phase.
			mgr, _ := phase.Open(phase.DefaultPath())
			cur := mgr.Current()
			next := nextPhase(cur)

			// Log stats.
			lb, _ := logbook.Open("")
			entries, _ := lb.Entries()

			totalLogged := len(entries)
			totalLabeled := 0
			totalUseful := 0
			for _, e := range entries {
				if e.Feedback != nil {
					if s, ok := e.Feedback.(string); ok && s != "" {
						totalLabeled++
						switch s {
						case "useful", "relevant":
							totalUseful++
						}
					}
				}
			}

			// Latency.
			var p95Latency float64
			if len(entries) > 0 {
				latencies := make([]float64, len(entries))
				for i, e := range entries {
					latencies[i] = float64(e.DurationMS)
				}
				p95Latency = percentile(latencies, 0.95)
			}

			// Label rate.
			labelRate := 0.0
			if totalLogged > 0 {
				labelRate = float64(totalLabeled) / float64(totalLogged) * 100
			}

			// Useful rate.
			usefulRate := 0.0
			if totalLabeled > 0 {
				usefulRate = float64(totalUseful) / float64(totalLabeled) * 100
			}

			if jsonOut {
				return printGateJSON(cmd, cur, next, totalLogged, totalLabeled,
					labelRate, p95Latency, usefulRate)
			}
			return printGateHuman(cmd, cur, next, totalLogged, totalLabeled,
				labelRate, p95Latency, usefulRate)
		},
	}
	cmd.Flags().BoolVar(&jsonOut, "json", false, "JSON output")
	return cmd
}

func nextPhase(cur phase.Phase) phase.Phase {
	switch cur {
	case phase.Shadow:
		return phase.Stage1
	case phase.Stage1:
		return phase.Stage2
	case phase.Stage2:
		return phase.Live
	default:
		return cur
	}
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func printGateHuman(cmd *cobra.Command, cur, next phase.Phase,
	totalLogged, totalLabeled int, labelRate, p95Latency, usefulRate float64) error {

	out := cmd.OutOrStdout()
	fmt.Fprintf(out, "\n  Phase: %s → %s\n\n", cur, next)

	type gate struct {
		name      string
		current   string
		threshold string
		pass      bool
		bar       string
	}

	// Gate thresholds from quiet-criteria §7 — different per transition.
	var gates []gate
	switch cur {
	case phase.Shadow:
		// quiet → dev (§7.1)
		gates = []gate{
			{
				name:      "Queries logged",
				current:   fmt.Sprintf("%d", totalLogged),
				threshold: "≥ 200",
				pass:      totalLogged >= 200,
				bar:       progressBar(totalLogged, 200),
			},
			{
				name:      "Queries labelled",
				current:   fmt.Sprintf("%d (%.0f%%)", totalLabeled, labelRate),
				threshold: "≥ 50 (25%)",
				pass:      totalLabeled >= 50 && labelRate >= 25,
				bar:       progressBar(totalLabeled, 50),
			},
			{
				name:      "p95 latency",
				current:   fmt.Sprintf("%.0fms", p95Latency),
				threshold: "≤ 500ms",
				pass:      p95Latency <= 500,
				bar:       progressBarInverse(p95Latency, 500),
			},
		}
	case phase.Stage1:
		// dev → test (§7.2) — useful rate matters here
		gates = []gate{
			{
				name:      "Queries logged",
				current:   fmt.Sprintf("%d", totalLogged),
				threshold: "≥ 1000",
				pass:      totalLogged >= 1000,
				bar:       progressBar(totalLogged, 1000),
			},
			{
				name:      "Queries labelled",
				current:   fmt.Sprintf("%d", totalLabeled),
				threshold: "≥ 200",
				pass:      totalLabeled >= 200,
				bar:       progressBar(totalLabeled, 200),
			},
			{
				name:      "Useful rate",
				current:   fmt.Sprintf("%.1f%%", usefulRate),
				threshold: "≥ 75%",
				pass:      usefulRate >= 75,
				bar:       progressBarInt(int(usefulRate), 75),
			},
			{
				name:      "p95 latency",
				current:   fmt.Sprintf("%.0fms", p95Latency),
				threshold: "≤ 500ms",
				pass:      p95Latency <= 500,
				bar:       progressBarInverse(p95Latency, 500),
			},
		}
	default:
		// test → live — same as dev but with rolling evaluation
		gates = []gate{
			{
				name:      "Queries logged",
				current:   fmt.Sprintf("%d", totalLogged),
				threshold: "≥ 5000",
				pass:      totalLogged >= 5000,
				bar:       progressBar(totalLogged, 5000),
			},
			{
				name:      "Queries labelled",
				current:   fmt.Sprintf("%d", totalLabeled),
				threshold: "≥ 1000",
				pass:      totalLabeled >= 1000,
				bar:       progressBar(totalLabeled, 1000),
			},
			{
				name:      "Useful rate",
				current:   fmt.Sprintf("%.1f%%", usefulRate),
				threshold: "≥ 75% (4-week rolling)",
				pass:      usefulRate >= 75,
				bar:       progressBarInt(int(usefulRate), 75),
			},
			{
				name:      "p95 latency",
				current:   fmt.Sprintf("%.0fms", p95Latency),
				threshold: "≤ 500ms",
				pass:      p95Latency <= 500,
				bar:       progressBarInverse(p95Latency, 500),
			},
		}
	}

	allPass := true
	for _, g := range gates {
		status := "  ✅ "
		if !g.pass {
			status = "  ❌ "
			allPass = false
		}
		fmt.Fprintf(out, "%s%-18s %s  (threshold: %s)\n", status, g.name, g.current, g.threshold)
		if g.bar != "" {
			fmt.Fprintf(out, "     %s\n", g.bar)
		}
	}

	fmt.Fprintf(out, "\n")
	if allPass {
		fmt.Fprintf(out, "  🎉 ALL GATES PASS — ready to promote:\n")
		fmt.Fprintf(out, "     rag --phase-set %s --phase-ack\n\n", next)
	} else {
		fmt.Fprintf(out, "  ⏳ Not yet ready. Keep using the system.\n")
		fmt.Fprintf(out, "     The rag-query skill fires automatically on relevant questions.\n")
		fmt.Fprintf(out, "     Run `rag autosync` weekly to keep labels current.\n\n")
	}

	return nil
}

func printGateJSON(cmd *cobra.Command, cur, next phase.Phase,
	totalLogged, totalLabeled int, labelRate, p95Latency, usefulRate float64) error {

	type gateResult struct {
		Name      string  `json:"name"`
		Current   string  `json:"current"`
		Threshold string  `json:"threshold"`
		Pass      bool    `json:"pass"`
		Value     float64 `json:"value"`
	}

	var gates []gateResult
	switch cur {
	case phase.Shadow:
		gates = []gateResult{
			{"queries_logged", fmt.Sprintf("%d", totalLogged), ">= 200", totalLogged >= 200, float64(totalLogged)},
			{"queries_labeled", fmt.Sprintf("%d (%.0f%%)", totalLabeled, labelRate), ">= 50 (25%)", totalLabeled >= 50 && labelRate >= 25, float64(totalLabeled)},
			{"p95_latency", fmt.Sprintf("%.0fms", p95Latency), "<= 500ms", p95Latency <= 500, p95Latency},
		}
	case phase.Stage1:
		gates = []gateResult{
			{"queries_logged", fmt.Sprintf("%d", totalLogged), ">= 1000", totalLogged >= 1000, float64(totalLogged)},
			{"queries_labeled", fmt.Sprintf("%d", totalLabeled), ">= 200", totalLabeled >= 200, float64(totalLabeled)},
			{"useful_rate", fmt.Sprintf("%.1f%%", usefulRate), ">= 75%", usefulRate >= 75, usefulRate},
			{"p95_latency", fmt.Sprintf("%.0fms", p95Latency), "<= 500ms", p95Latency <= 500, p95Latency},
		}
	default:
		gates = []gateResult{
			{"queries_logged", fmt.Sprintf("%d", totalLogged), ">= 5000", totalLogged >= 5000, float64(totalLogged)},
			{"queries_labeled", fmt.Sprintf("%d", totalLabeled), ">= 1000", totalLabeled >= 1000, float64(totalLabeled)},
			{"useful_rate", fmt.Sprintf("%.1f%%", usefulRate), ">= 75%", usefulRate >= 75, usefulRate},
			{"p95_latency", fmt.Sprintf("%.0fms", p95Latency), "<= 500ms", p95Latency <= 500, p95Latency},
		}
	}

	allPass := true
	for _, g := range gates {
		if !g.Pass {
			allPass = false
			break
		}
	}
	out := map[string]any{
		"current_phase": cur.String(),
		"next_phase":    next.String(),
		"ready":         allPass,
		"gates":         gates,
	}
	enc := json.NewEncoder(cmd.OutOrStdout())
	enc.SetIndent("", "  ")
	return enc.Encode(out)
}

func progressBar(current, target int) string {
	if target <= 0 {
		return ""
	}
	pct := float64(current) / float64(target) * 100
	if pct > 100 {
		pct = 100
	}
	width := 20
	filled := int(pct / 100 * float64(width))
	bar := strings.Repeat("█", filled) + strings.Repeat("░", width-filled)
	return fmt.Sprintf("[%s] %d/%d (%.0f%%)", bar, current, target, pct)
}

func progressBarInt(current, target int) string {
	pct := float64(current) / float64(target) * 100
	if pct > 100 {
		pct = 100
	}
	width := 20
	filled := int(pct / 100 * float64(width))
	bar := strings.Repeat("█", filled) + strings.Repeat("░", width-filled)
	return fmt.Sprintf("[%s] %d%% / ≥%d%%", bar, current, target)
}

func progressBarInverse(current, target float64) string {
	if target <= 0 {
		return ""
	}
	pct := (1 - current/target) * 100
	if pct < 0 {
		pct = 0
	}
	width := 20
	filled := int(pct / 100 * float64(width))
	bar := strings.Repeat("█", filled) + strings.Repeat("░", width-filled)
	return fmt.Sprintf("[%s] %.0fms / ≤%.0fms (%.0f%% headroom)", bar, current, target, pct)
}
