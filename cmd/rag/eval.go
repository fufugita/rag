package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/spf13/cobra"

	"rag/internal/embedder"
	"rag/internal/eval"
	"rag/internal/search"
	"rag/internal/store"
)

func newEvalCmd() *cobra.Command {
	var (
		setName   string
		init      bool
		report    bool
		modelPath string
		storePath string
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

			metrics, err := eval.Eval(qs, resultsFor)
			if err != nil {
				return err
			}

			if report {
				printEvalReport(cmd, qs, resultsFor, metrics)
			} else {
				fmt.Fprintf(cmd.OutOrStdout(), "eval set: %s (%d queries)\n", setName, len(qs))
				fmt.Fprintf(cmd.OutOrStdout(), "  Precision@5  : %.3f (min %.2f) %s\n",
					metrics.PrecisionAt5, eval.PrecisionAt5Min, passMark(metrics.PrecisionAt5, eval.PrecisionAt5Min))
				fmt.Fprintf(cmd.OutOrStdout(), "  MRR          : %.3f (min %.2f) %s\n",
					metrics.MRR, eval.MRRMin, passMark(metrics.MRR, eval.MRRMin))
				fmt.Fprintf(cmd.OutOrStdout(), "  nDCG@10      : %.3f (min %.2f) %s\n",
					metrics.NDCGAt10, eval.NDCGAt10Min, passMark(metrics.NDCGAt10, eval.NDCGAt10Min))
				fmt.Fprintf(cmd.OutOrStdout(), "  Recall@10    : %.3f (min %.2f) %s\n",
					metrics.RecallAt10, eval.RecallAt10Min, passMark(metrics.RecallAt10, eval.RecallAt10Min))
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

// hitsToEvalResults converts store hits to eval.Results (ranked).
func hitsToEvalResults(hits []store.Hit) []eval.Result {
	out := make([]eval.Result, len(hits))
	for i, h := range hits {
		out[i] = eval.Result{ChunkID: h.Chunk.ID, SourcePath: h.Chunk.SourcePath}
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

// printEvalReport writes a per-query human-readable report.
func printEvalReport(cmd *cobra.Command, qs []eval.Query, resultsFor func(eval.Query) ([]eval.Result, error), m eval.Metrics) {
	fmt.Fprintf(cmd.OutOrStdout(), "=== Eval report (%d queries) ===\n", len(qs))
	for i, q := range qs {
		results, err := resultsFor(q)
		if err != nil {
			fmt.Fprintf(cmd.OutOrStdout(), "%2d. %-50s ERROR: %v\n", i+1, q.Query, err)
			continue
		}
		var top []string
		for _, r := range results[:min(3, len(results))] {
			top = append(top, filepath.Base(r.SourcePath))
		}
		fmt.Fprintf(cmd.OutOrStdout(), "%2d. %-50s top3=%v\n", i+1, q.Query, top)
	}
	fmt.Fprintf(cmd.OutOrStdout(), "\n  Precision@5  : %.3f\n", m.PrecisionAt5)
	fmt.Fprintf(cmd.OutOrStdout(), "  MRR          : %.3f\n", m.MRR)
	fmt.Fprintf(cmd.OutOrStdout(), "  nDCG@10      : %.3f\n", m.NDCGAt10)
	fmt.Fprintf(cmd.OutOrStdout(), "  Recall@10    : %.3f\n", m.RecallAt10)
	fmt.Fprintf(cmd.OutOrStdout(), "  verdict      : %s\n", verdict(m))
}

var _ = bufio.NewReader
var _ = json.Marshal
