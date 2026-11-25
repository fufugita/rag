package main

import (
	"encoding/json"
	"fmt"
	"os"
	"time"

	"github.com/spf13/cobra"

	"rag/internal/chunker"
	"rag/internal/embedder"
	"rag/internal/logbook"
	"rag/internal/phase"
	"rag/internal/store"
)

func newStatsCmd() *cobra.Command {
	var (
		jsonOut   bool
		modelPath string
		storePath string
	)
	cmd := &cobra.Command{
		Use:   "stats",
		Short: "Show corpus / eval / phase visibility",
		Long: `Print corpus stats (chunk count, model version, corpus hash, last index
time), eval set status, and the current rollout phase (quiet). Human-readable
by default; --json for machine output (D-07).`,
		RunE: func(cmd *cobra.Command, args []string) error {
			if modelPath == "" {
				modelPath = embedder.DefaultModelDir()
			}
			if storePath == "" {
				storePath = defaultStorePath()
			}
			st, err := store.Open(storePath)
			if err != nil {
				return fmt.Errorf("open store: %w", err)
			}
			defer st.Close()

			count, _ := st.Count()
			corpusHash, _ := st.CorpusHash()
			entries, _ := st.FileEntries()
			byCorpus, _ := st.CountByCorpus()

			// Phase state.
			mgr, _ := phase.Open(phase.DefaultPath())
			curPhase := mgr.Current()

			// Last indexed time = max mtime across chunks.
			var lastIndexed int64
			all, _ := st.GetAll()
			for _, c := range all {
				if c.MTime > lastIndexed {
					lastIndexed = c.MTime
				}
			}
			// Distinct model versions present in the index.
			modelVersions := map[string]bool{}
			for _, c := range all {
				modelVersions[c.ModelVersion] = true
			}
			mvs := []string{}
			for mv := range modelVersions {
				mvs = append(mvs, mv)
			}
			if len(mvs) == 0 {
				mvs = []string{embedder.ModelVersion}
			}

			// Log count.
			lb, _ := logbook.Open("")
			logCount, _ := lb.Count()

			stats := map[string]any{
				"corpus": map[string]any{
					"chunks":          count,
					"files":           len(entries),
					"corpus_hash":     corpusHash,
					"model_versions":  mvs,
					"last_indexed_ts": time.Unix(lastIndexed, 0).UTC().Format(time.RFC3339),
				},
				"eval": map[string]any{
					"sets_dir": evalSetsDir(),
				},
				"log": map[string]any{
					"path":  lb.Path(),
					"lines": logCount,
				},
				"phase": curPhase.String(),
			}

			if jsonOut {
				enc := json.NewEncoder(cmd.OutOrStdout())
				enc.SetIndent("", "  ")
				return enc.Encode(stats)
			}

			fmt.Fprintf(cmd.OutOrStdout(), "rag stats\n")
			fmt.Fprintf(cmd.OutOrStdout(), "  phase        : %s\n", curPhase)
			fmt.Fprintf(cmd.OutOrStdout(), "  chunks       : %d\n", count)
			fmt.Fprintf(cmd.OutOrStdout(), "  corpus hash  : %s\n", corpusHash)
			fmt.Fprintf(cmd.OutOrStdout(), "  model version: %v\n", mvs)
			fmt.Fprintf(cmd.OutOrStdout(), "  last indexed : %s\n", time.Unix(lastIndexed, 0).UTC().Format(time.RFC3339))
			fmt.Fprintf(cmd.OutOrStdout(), "  per-corpus   :\n")
			// Iterate KnownCorpora so newly added corpora (e.g. sessions) show
			// up without editing this list; fall back to whatever the store
			// actually holds if a corpus is present but not in KnownCorpora.
			seen := map[string]bool{}
			for _, cn := range chunker.KnownCorpora {
				seen[cn] = true
				n := byCorpus[cn]
				ch, _ := st.CorpusHash(cn)
				fmt.Fprintf(cmd.OutOrStdout(), "    %-12s %6d chunks  hash=%s\n", cn, n, shortHash(ch))
			}
			for cn, n := range byCorpus {
				if !seen[cn] {
					ch, _ := st.CorpusHash(cn)
					fmt.Fprintf(cmd.OutOrStdout(), "    %-12s %6d chunks  hash=%s\n", cn, n, shortHash(ch))
				}
			}
			byMV, _ := st.CountByModelVersion()
			if len(byMV) > 1 {
				fmt.Fprintf(cmd.OutOrStdout(), "  per-model    :\n")
				for mv, n := range byMV {
					fmt.Fprintf(cmd.OutOrStdout(), "    %-35s %6d chunks\n", mv, n)
				}
			}
			fmt.Fprintf(cmd.OutOrStdout(), "  log lines    : %d (%s)\n", logCount, lb.Path())
			fmt.Fprintf(cmd.OutOrStdout(), "  eval sets    : %s\n", evalSetsDir())
			return nil
		},
	}
	cmd.Flags().BoolVar(&jsonOut, "json", false, "JSON output (D-07)")
	cmd.Flags().StringVar(&modelPath, "model-path", "", "override model directory")
	cmd.Flags().StringVar(&storePath, "store-path", "", "override store DB path")
	return cmd
}

// evalSetsDir returns ~/.local/share/rag/eval/.
func evalSetsDir() string {
	if d, err := os.UserHomeDir(); err == nil {
		return d + "/.local/share/rag/eval"
	}
	return ".local/share/rag/eval"
}
