package main

import (
	"encoding/json"
	"fmt"
	"os"
	"time"

	"github.com/spf13/cobra"

	"rag/internal/embedder"
	"rag/internal/logbook"
	"rag/internal/search"
	"rag/internal/store"
)

func newSearchCmd() *cobra.Command {
	var (
		topK       int
		calledFrom string
		noLog      bool
		modelPath  string
		storePath  string
		corpus     string
	)
	cmd := &cobra.Command{
		Use:   "search <query>",
		Short: "Semantic search over the indexed corpus",
		Long: `Embed the query (search_query: prefix), brute-force k-NN over the local
vector store, and return ranked chunks as JSON. Every query is logged to
~/.local/share/rag/log.jsonl (quiet mode) unless --no-log.

Model-version drift is a hard error: if the stored index was built with a
different model than the running binary, search refuses (quiet-criteria §6.2).`,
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

			// Model-version drift check inside search.Search.
			hits, err := search.Search(e, st, query, topK, corpus)
			if err != nil {
				return err
			}

			duration := time.Since(start)

			// Shadow logging (unless --no-log, used by eval runs).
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
					CalledFrom:      logbook.CalledFrom(calledFrom),
					DurationMS:      duration.Milliseconds(),
					Phase:           logbook.PhaseShadow,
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

			// JSON output (D-06: JSON always). Slim result schema: provenance +
			// score + snippet, never the 768-dim vector blob.
			type searchResult struct {
				Rank       int     `json:"rank"`
				ChunkID    string  `json:"chunk_id"`
				SourcePath string  `json:"source_path"`
				Corpus     string  `json:"corpus"`
				Section    string  `json:"section"`
				Score      float64 `json:"score"`
				Snippet    string  `json:"snippet"`
			}
			out := struct {
				Query        string         `json:"query"`
				TopK         int            `json:"top_k"`
				DurationMS   int64          `json:"duration_ms"`
				ModelVersion string         `json:"model_version"`
				Results      []searchResult `json:"results"`
			}{
				Query: query, TopK: topK, DurationMS: duration.Milliseconds(),
				ModelVersion: e.ModelVersion(),
				Results:      make([]searchResult, 0, len(hits)),
			}
			for i, h := range hits {
				out.Results = append(out.Results, searchResult{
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
			enc.SetIndent("", "  ")
			return enc.Encode(out)
		},
	}
	cmd.Flags().IntVar(&topK, "top-k", 10, "number of results (default 10)")
	cmd.Flags().StringVar(&calledFrom, "called-from", "manual", "manual | script | callback")
	cmd.Flags().BoolVar(&noLog, "no-log", false, "skip quiet JSONL logging (for eval runs)")
	cmd.Flags().StringVar(&modelPath, "model-path", "", "override model directory")
	cmd.Flags().StringVar(&storePath, "store-path", "", "override store DB path")
	cmd.Flags().StringVar(&corpus, "corpus", "all", "filter to corpus: wiki | claude-mem | mempalace | all")
	return cmd
}

// hitsToResults converts store hits to logbook results (ranked 1..n).
func hitsToResults(hits []store.Hit) []logbook.Result {
	out := make([]logbook.Result, len(hits))
	for i, h := range hits {
		out[i] = logbook.Result{
			ChunkID:    h.Chunk.ID,
			SourcePath: h.Chunk.SourcePath,
			Section:    h.Chunk.Section,
			Score:      h.Score,
			Rank:       i + 1,
		}
	}
	return out
}

// snippet truncates text to at most n chars (with ellipsis) for display.
func snippet(text string, n int) string {
	if len(text) <= n {
		return text
	}
	return text[:n] + "…"
}

var _ = os.Stderr
