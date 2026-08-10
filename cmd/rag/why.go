package main

import (
	"encoding/json"
	"fmt"

	"github.com/spf13/cobra"

	"rag/internal/embedder"
	"rag/internal/logbook"
	"rag/internal/noise"
	"rag/internal/search"
	"rag/internal/store"
)

func newWhyCmd() *cobra.Command {
	var (
		topK      int
		corpus    string
		jsonOut   bool
		modelPath string
		storePath string
	)
	cmd := &cobra.Command{
		Use:   "why <query>",
		Short: "Show WHY a query returned its results (score breakdown + noise)",
		Long: `Explain a query's retrieval: for each hit show the cosine score,
the corpus trust weight (federated ranking), the effective score (cosine x
weight), and the source. Also shows the query's noise status from past
operator feedback (Phase 7c).

  rag why "sql injection" --top-k 3
  rag why "xss" --corpus writeups --json`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if modelPath == "" {
				modelPath = embedder.DefaultModelDir()
			}
			if storePath == "" {
				storePath = defaultStorePath()
			}
			query := args[0]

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

			type whyHit struct {
				Rank           int     `json:"rank"`
				SourcePath     string  `json:"source_path"`
				Corpus         string  `json:"corpus"`
				Section        string  `json:"section"`
				Cosine         float64 `json:"cosine"`
				TrustWeight    float64 `json:"trust_weight"`
				EffectiveScore float64 `json:"effective_score"`
				Snippet        string  `json:"snippet"`
			}
			out := struct {
				Query       string   `json:"query"`
				Hits        []whyHit `json:"hits"`
				NoiseStatus string   `json:"noise_status"`
				NoiseScore  *float64 `json:"noise_score,omitempty"`
			}{Query: query, NoiseStatus: "unknown (no feedback yet)"}

			for i, h := range hits {
				cos := h.Score / trustWeight(h.Chunk.SourceCorpus) // reverse the weight
				wh := whyHit{
					Rank:           i + 1,
					SourcePath:     h.Chunk.SourcePath,
					Corpus:         h.Chunk.SourceCorpus,
					Section:        h.Chunk.Section,
					Cosine:         cos,
					TrustWeight:    trustWeight(h.Chunk.SourceCorpus),
					EffectiveScore: h.Score,
					Snippet:        snippet(h.Chunk.Text, 120),
				}
				out.Hits = append(out.Hits, wh)
			}

			// Noise status from past feedback (match by normalized query).
			lb, err := logbook.Open("")
			if err == nil {
				if entries, err := lb.Entries(); err == nil {
					norm := logbook.NormalizeQuery(query)
					for _, en := range entries {
						if logbook.NormalizeQuery(en.Query) == norm {
							score, n := noise.NoiseScore(en)
							if n > 0 {
								out.NoiseScore = &score
								if noise.IsNoisy(score) {
									out.NoiseStatus = "NOISY (majority of past retrievals dismissed)"
								} else {
									out.NoiseStatus = "not noisy (past retrievals useful)"
								}
								break
							}
						}
					}
				}
			}

			if jsonOut {
				enc := json.NewEncoder(cmd.OutOrStdout())
				enc.SetIndent("", "  ")
				return enc.Encode(out)
			}

			fmt.Fprintf(cmd.OutOrStdout(), "rag why %q (%d hits)\n", query, len(out.Hits))
			fmt.Fprintf(cmd.OutOrStdout(), "  noise: %s", out.NoiseStatus)
			if out.NoiseScore != nil {
				fmt.Fprintf(cmd.OutOrStdout(), " (score %.2f)", *out.NoiseScore)
			}
			fmt.Fprintln(cmd.OutOrStdout())
			fmt.Fprintln(cmd.OutOrStdout(), "  rank  cosine  weight  effective  corpus       source")
			for _, h := range out.Hits {
				fmt.Fprintf(cmd.OutOrStdout(), "  %-4d %6.3f  %5.2f   %8.3f   %-12s %.70s\n",
					h.Rank, h.Cosine, h.TrustWeight, h.EffectiveScore, h.Corpus, h.SourcePath)
			}
			return nil
		},
	}
	cmd.Flags().IntVar(&topK, "top-k", 5, "number of hits (default 5)")
	cmd.Flags().StringVar(&corpus, "corpus", "all", "filter: wiki | claude-mem | mempalace | writeups | cve | all")
	cmd.Flags().BoolVar(&jsonOut, "json", false, "JSON output")
	cmd.Flags().StringVar(&modelPath, "model-path", "", "override model directory")
	cmd.Flags().StringVar(&storePath, "store-path", "", "override store DB path")
	return cmd
}

// trustWeight returns the federated-ranking weight for a corpus.
func trustWeight(corpus string) float64 {
	if w, ok := store.DefaultTrustWeights[corpus]; ok {
		return w
	}
	return 1.0
}
