package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/spf13/cobra"

	"rag/internal/embedder"
	"rag/internal/eval"
	"rag/internal/search"
	"rag/internal/store"
)

func newEvalCmd() *cobra.Command {
	var (
		setName      string
		init         bool
		report       bool
		modelPath    string
		storePath    string
		receiptsPath string
		replayPath   string
		allowLegacy  bool
	)
	cmd := &cobra.Command{
		Use:   "eval",
		Short: "Run the retrieval eval harness (P@5, MRR, nDCG@10, Recall@10)",
		Long: `Evaluate retrieval quality against a frozen labelled eval set.

  rag eval --set <name>        run the set, print metrics, exit non-zero if a
                               threshold is missed (P@5>=0.50, MRR>=0.55,
                               nDCG@10>=0.60, Recall@10>=0.60).
  rag eval --set <name> --report  human-readable summary with per-query detail.
  rag eval --init              bootstrap a 20-query eval set at
                               ~/.local/share/rag/eval/<name>.jsonl (operator
                               labels relevant chunks manually).
  rag eval --receipts <path>   additionally write per-query ranked scoring
                               receipts (JSONL): query index/text, ranked chunk
                               IDs, source paths, scores, per-query metrics.
  rag eval --replay <path>     recompute metrics purely from a receipts file —
                               no embedder, no store. Strict contract: the
                               receipts must cover exactly the labeled queries
                               (one each, no duplicates/missing/unlabeled),
                               query text must match, and every receipt must
                               carry the set fingerprint matching the current
                               eval set (unbound receipts are rejected).
  rag eval --replay <path> --allow-legacy
                               explicitly accept UNBOUND (fingerprint-less)
                               legacy receipts, waiving label binding.
                               Diagnostics only — NEVER for gating.

Eval set format (JSONL): {"query": "...", "expected_chunk_ids": [...],
"expected_sources": [...]}`,
		RunE: func(cmd *cobra.Command, args []string) error {
			if setName == "" {
				setName = "default"
			}
			if modelPath == "" {
				modelPath = embedder.DefaultModelDir()
			}
			if storePath == "" {
				storePath = defaultStorePath()
			}

			setPath := filepath.Join(eval.DefaultEvalDir(), setName+".jsonl")

			if receiptsPath != "" && replayPath != "" {
				return fmt.Errorf("--receipts and --replay are mutually exclusive")
			}
			if allowLegacy && replayPath == "" {
				return fmt.Errorf("--allow-legacy applies only to --replay")
			}

			if init {
				return initEvalSet(cmd, setPath)
			}

			// Load the frozen set.
			qs, err := eval.LoadSet(setPath)
			if err != nil {
				return fmt.Errorf("load eval set %s: %w", setPath, err)
			}
			if len(qs) == 0 {
				return fmt.Errorf("eval set %s is empty; run `rag eval --init` first", setPath)
			}

			// Replay mode: recompute metrics from saved receipts — no embedder,
			// no store. Same receipts in must yield the same metrics out.
			if replayPath != "" {
				receipts, err := eval.LoadReceipts(replayPath)
				if err != nil {
					return fmt.Errorf("load receipts %s: %w", replayPath, err)
				}
				if allowLegacy {
					// Diagnostic-only: a legacy unbound replay can NEVER be a
					// gate. Metrics are printed for inspection but the run
					// always exits nonzero (exit 3), even when the numbers
					// would pass thresholds — a passing diagnostic must be
					// indistinguishable from a failing one in exit status.
					diag, err := eval.ReplayReceiptsLegacyUnbound(qs, receipts)
					if err != nil {
						return err
					}
					fmt.Fprintln(cmd.ErrOrStderr(), diag.Warning)
					printEvalMetrics(cmd, setName, len(qs), diag.Metrics)
					fmt.Fprintf(cmd.OutOrStdout(), "  replayed from : %s (%d receipts)\n", replayPath, len(receipts))
					fmt.Fprintln(cmd.OutOrStdout(), "  verdict       : DIAGNOSTIC-ONLY (unbound legacy replay) — NOT A GATE")
					os.Exit(3)
				}
				metrics, err := eval.ReplayReceipts(qs, receipts)
				if err != nil {
					return err
				}
				printEvalMetrics(cmd, setName, len(qs), metrics)
				fmt.Fprintf(cmd.OutOrStdout(), "  replayed from : %s (%d receipts)\n", replayPath, len(receipts))
				if !metrics.Passed() {
					os.Exit(1)
				}
				return nil
			}

			// Search-backed resultsFor.
			e, err := embedder.New(modelPath)
			if err != nil {
				return fmt.Errorf("load embedder: %w", err)
			}
			defer e.Close()
			st, err := store.Open(storePath)
			if err != nil {
				return fmt.Errorf("open store: %w", err)
			}
			defer st.Close()

			resultsFor := func(q eval.Query) ([]eval.Result, error) {
				hits, err := search.Search(e, st, q.Query, 10)
				if err != nil {
					return nil, err
				}
				return hitsToEvalResults(hits), nil
			}

			metrics, receipts, err := eval.EvalWithReceipts(qs, resultsFor)
			if err != nil {
				return err
			}

			if receiptsPath != "" {
				if err := eval.WriteReceipts(receiptsPath, receipts); err != nil {
					return fmt.Errorf("write receipts %s: %w", receiptsPath, err)
				}
				fmt.Fprintf(cmd.OutOrStdout(), "receipts: %d scored queries -> %s\n", len(receipts), receiptsPath)
			}

			if report {
				printEvalReport(cmd, qs, receipts, metrics)
			} else {
				printEvalMetrics(cmd, setName, len(qs), metrics)
			}

			if !metrics.Passed() {
				os.Exit(1)
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&setName, "set", "default", "eval set name")
	cmd.Flags().BoolVar(&init, "init", false, "bootstrap a new eval set (operator labels manually)")
	cmd.Flags().BoolVar(&report, "report", false, "human-readable report with per-query detail")
	cmd.Flags().StringVar(&modelPath, "model-path", "", "override model directory")
	cmd.Flags().StringVar(&storePath, "store-path", "", "override store DB path")
	cmd.Flags().StringVar(&receiptsPath, "receipts", "", "write per-query ranked scoring receipts (JSONL) to this path")
	cmd.Flags().StringVar(&replayPath, "replay", "", "recompute metrics from a receipts file (no embedder/store); mutually exclusive with --receipts")
	cmd.Flags().BoolVar(&allowLegacy, "allow-legacy", false, "with --replay only: accept UNBOUND (fingerprint-less) legacy receipts, explicitly waiving label binding. Non-gating; diagnostics on pre-fingerprint files only.")
	return cmd
}

// initEvalSet bootstraps a new eval set from a template of realistic queries.
func initEvalSet(cmd *cobra.Command, setPath string) error {
	seed := []eval.Query{
		{Query: "how does nmap detect service versions", ExpectedChunkIDs: nil, ExpectedSources: []string{"recon-pipeline"}},
		{Query: "memory layers and session memory stack", ExpectedSources: []string{"memory-layers"}},
		{Query: "sliver C2 setup playbook", ExpectedSources: []string{"sliver-c2-setup"}},
		{Query: "pentest report writing structure", ExpectedSources: []string{"reporting"}},
		{Query: "knowledge-base rules of engagement", ExpectedSources: []string{"knowledge-base"}},
		{Query: "tooling runtime inventory", ExpectedSources: []string{"tooling"}},
		{Query: "manual cron trigger workflow", ExpectedSources: []string{"manual-cron-trigger"}},
		{Query: "vault federation registry", ExpectedSources: []string{"vault-registry"}},
	}
	// Pad to 20 with generic-but-realistic queries.
	more := []string{
		"PARA method knowledge management",
		"offensive security methodology",
		"reconnaissance pipeline for pentests",
		"lab environment setup",
		"audit findings and lint results",
		"mempalace knowledge graph",
		"project automation pentest",
		"entity mempalace for security tools",
		"playbook for reproducing tool configs",
		"sources bibliography research",
		"areas of responsibility",
		"workflow rules and constraints",
	}
	for _, q := range more {
		seed = append(seed, eval.Query{Query: q})
	}
	if err := eval.SaveSet(setPath, seed); err != nil {
		return fmt.Errorf("save eval set: %w", err)
	}
	fmt.Fprintf(cmd.OutOrStdout(), "Wrote %d-query eval set to %s\n", len(seed), setPath)
	fmt.Fprintf(cmd.OutOrStdout(), "Edit the file to label expected_chunk_ids / expected_sources for each query.\n")
	return nil
}

// hitsToEvalResults converts store hits to eval.Results (ranked). The store's
// SQL ranking has no secondary tie key, so equal-score hits arrive in
// unspecified row order; a stable chunk-ID tie-break here makes the eval input
// ordering — and therefore the metrics — reproducible across runs (T6-E1).
func hitsToEvalResults(hits []store.Hit) []eval.Result {
	sorted := append([]store.Hit(nil), hits...)
	sort.SliceStable(sorted, func(i, j int) bool {
		if sorted[i].Score != sorted[j].Score {
			return sorted[i].Score > sorted[j].Score
		}
		return sorted[i].Chunk.ID < sorted[j].Chunk.ID
	})
	out := make([]eval.Result, len(sorted))
	for i, h := range sorted {
		out[i] = eval.Result{ChunkID: h.Chunk.ID, SourcePath: h.Chunk.SourcePath, Score: h.Score}
	}
	return out
}

func passMark(got, min float64) string {
	if got >= min {
		return "PASS"
	}
	return "FAIL"
}

func verdict(m eval.Metrics) string {
	if m.Passed() {
		return "ALL GATES PASS"
	}
	return "THRESHOLDS MISSED"
}

// printEvalMetrics prints the standard four-metric summary with thresholds.
func printEvalMetrics(cmd *cobra.Command, setName string, nQueries int, m eval.Metrics) {
	fmt.Fprintf(cmd.OutOrStdout(), "eval set: %s (%d queries)\n", setName, nQueries)
	fmt.Fprintf(cmd.OutOrStdout(), "  Precision@5  : %.3f (min %.2f) %s\n",
		m.PrecisionAt5, eval.PrecisionAt5Min, passMark(m.PrecisionAt5, eval.PrecisionAt5Min))
	fmt.Fprintf(cmd.OutOrStdout(), "  MRR          : %.3f (min %.2f) %s\n",
		m.MRR, eval.MRRMin, passMark(m.MRR, eval.MRRMin))
	fmt.Fprintf(cmd.OutOrStdout(), "  nDCG@10      : %.3f (min %.2f) %s\n",
		m.NDCGAt10, eval.NDCGAt10Min, passMark(m.NDCGAt10, eval.NDCGAt10Min))
	fmt.Fprintf(cmd.OutOrStdout(), "  Recall@10    : %.3f (min %.2f) %s\n",
		m.RecallAt10, eval.RecallAt10Min, passMark(m.RecallAt10, eval.RecallAt10Min))
}

// printEvalReport writes a per-query human-readable report from the captured
// receipts — the same ranked slices that produced the metrics, not a separate
// re-search (T6-E1: displayed examples must be exact scoring evidence).
func printEvalReport(cmd *cobra.Command, qs []eval.Query, receipts []eval.Receipt, m eval.Metrics) {
	fmt.Fprintf(cmd.OutOrStdout(), "=== Eval report (%d queries, %d scored) ===\n", len(qs), len(receipts))
	for _, r := range receipts {
		var top []string
		for _, res := range r.Results[:min(3, len(r.Results))] {
			top = append(top, filepath.Base(res.SourcePath))
		}
		fmt.Fprintf(cmd.OutOrStdout(), "%2d. %-50s top3=%v P@5=%.2f MRR=%.3f nDCG=%.3f R@10=%.3f\n",
			r.QueryIndex+1, r.Query, top, r.Metrics.PrecisionAt5, r.Metrics.MRR, r.Metrics.NDCGAt10, r.Metrics.RecallAt10)
	}
	fmt.Fprintf(cmd.OutOrStdout(), "\n  Precision@5  : %.3f\n", m.PrecisionAt5)
	fmt.Fprintf(cmd.OutOrStdout(), "  MRR          : %.3f\n", m.MRR)
	fmt.Fprintf(cmd.OutOrStdout(), "  nDCG@10      : %.3f\n", m.NDCGAt10)
	fmt.Fprintf(cmd.OutOrStdout(), "  Recall@10    : %.3f\n", m.RecallAt10)
	fmt.Fprintf(cmd.OutOrStdout(), "  verdict      : %s\n", verdict(m))
}

var _ = bufio.NewReader
var _ = json.Marshal
