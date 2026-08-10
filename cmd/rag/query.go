package main

import (
	"encoding/json"
	"fmt"
	"os"
	"time"

	"github.com/spf13/cobra"

	"rag/internal/embedder"
	"rag/internal/logbook"
	"rag/internal/phase"
	"rag/internal/search"
	"rag/internal/store"
)

// newQueryCmd implements the Phase 4a script tool contract (rag-query):
// strict JSON-in/JSON-out retrieval for a calling agent. Unlike `rag search`
// (human-facing with indented JSON), `rag query` guarantees:
//   - compact JSON on stdout, one object, never prose (nothing else on stdout)
//   - stable exit codes: 0 = results (possibly empty), 1 = hard error
//   - logs with called_from=script by default
//
// Contract (documented in 03-SUMMARY / Phase 4a):
//
//	Input:  rag query "question" [--top-k N] [--corpus c] [--called-from x]
//	Output: {"query": "...", "results": [{"rank","chunk_id","source_path",
//	        "corpus","section","score","snippet"}], "duration_ms": N}
//
// The caller treats results as candidate CONTEXTS, never as the answer.
func newQueryCmd() *cobra.Command {
	var (
		topK       int
		corpus     string
		calledFrom string
		noLog      bool
		modelPath  string
		storePath  string
	)
	cmd := &cobra.Command{
		Use:   "query <question>",
		Short: "Agent-tool retrieval: strict JSON in/out (rag-query contract)",
		Long: `Retrieval for a calling agent (Phase 4a contract). Emits ONLY compact
JSON on stdout — no prose, no warnings — and logs with called_from=script.

  rag query "how does nmap version detection work" --top-k 5
  rag query "sliver C2 setup" --corpus mempalace
  rag query "what did I do on client-engagement" --corpus claude-mem

Treat results as candidate CONTEXTS, not the answer. Exit 0 always on a served
query (even zero results); exit 1 on a hard error (drift, model load, store).`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if modelPath == "" {
				modelPath = embedder.DefaultModelDir()
			}
			if storePath == "" {
				storePath = defaultStorePath()
			}
			query := args[0]
			start := time.Now()

			// Check phase: callback calls are allowed in quiet mode (they log
			// but don't inject — that's how signal accumulates). In test+,
			// callback calls would inject results into the conversation.
			mgr, _ := phase.Open(phase.DefaultPath())
			curPhase := mgr.Current()
			cf := logbook.CalledFrom(calledFrom)
			if cf == "" {
				cf = logbook.CalledAgent
			}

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

			hits, err := search.Search(e, st, query, topK, corpus)
			if err != nil {
				return err
			}
			duration := time.Since(start)

			// Log with current phase (not hardcoded "quiet").
			if !noLog {
				corpusHash, _ := st.CorpusHash()
				entry := logbook.Entry{
					TS:              time.Now().UTC().Format("2006-01-02T15:04:05.000Z"),
					QueryID:         logbook.NewQueryID(),
					SessionID:       logbook.NewSessionID(),
					Query:           query,
					QueryNormalized: logbook.NormalizeQuery(query),
					TopK:            topK,
					Results:         hitsToResults(hits),
					CalledFrom:      cf,
					DurationMS:      duration.Milliseconds(),
					Phase:           logbook.Phase(curPhase.String()),
					PrevCorpusHash:  corpusHash,
					NewCorpusHash:   corpusHash,
					ModelVersion:    e.ModelVersion(),
					Feedback:        nil,
					Labelers:        nil,
				}
				if lb, err := logbook.Open(""); err == nil {
					_ = lb.Append(entry)
				}
			}

			// Compact JSON, nothing else on stdout.
			type qResult struct {
				Rank       int     `json:"rank"`
				ChunkID    string  `json:"chunk_id"`
				SourcePath string  `json:"source_path"`
				Corpus     string  `json:"corpus"`
				Section    string  `json:"section"`
				Score      float64 `json:"score"`
				Snippet    string  `json:"snippet"`
			}
			out := struct {
				Query        string    `json:"query"`
				Results      []qResult `json:"results"`
				DurationMS   int64     `json:"duration_ms"`
				ModelVersion string    `json:"model_version"`
			}{
				Query:        query,
				Results:      make([]qResult, 0, len(hits)),
				DurationMS:   duration.Milliseconds(),
				ModelVersion: e.ModelVersion(),
			}
			for i, h := range hits {
				out.Results = append(out.Results, qResult{
					Rank:       i + 1,
					ChunkID:    h.Chunk.ID,
					SourcePath: h.Chunk.SourcePath,
					Corpus:     h.Chunk.SourceCorpus,
					Section:    h.Chunk.Section,
					Score:      h.Score,
					Snippet:    snippet(h.Chunk.Text, 200),
				})
			}
			enc := json.NewEncoder(cmd.OutOrStdout())
			return enc.Encode(out)
		},
	}
	cmd.Flags().IntVar(&topK, "top-k", 5, "number of results (default 5, script-friendly)")
	cmd.Flags().StringVar(&corpus, "corpus", "all", "filter: wiki | claude-mem | mempalace | all")
	cmd.Flags().StringVar(&calledFrom, "called-from", "script", "manual | script | callback")
	cmd.Flags().BoolVar(&noLog, "no-log", false, "skip quiet JSONL logging")
	cmd.Flags().StringVar(&modelPath, "model-path", "", "override model directory")
	cmd.Flags().StringVar(&storePath, "store-path", "", "override store DB path")
	return cmd
}

var _ = os.Stderr
