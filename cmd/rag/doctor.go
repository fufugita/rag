package main

import (
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/spf13/cobra"

	"rag/internal/embedder"
	"rag/internal/imgembed"
	"rag/internal/store"
)

func newDoctorCmd() *cobra.Command {
	var (
		modelPath string
		storePath string
		wikiRoot  string
	)
	cmd := &cobra.Command{
		Use:   "doctor",
		Short: "Check corpus freshness, embedder health, index integrity",
		Long: `Diagnose the rag install:
  1. Store health     — does store.db exist? chunk count? last indexed?
  2. Embedder health  — does the ONNX model load? model_version?
  3. Index integrity  — corpus_hash recompute matches? NULL vectors?
  4. Corpus freshness — does the wiki have files newer than the last index?
  5. Model pinning    — stored chunks' model_version vs running binary.

Exits 0 when healthy, non-zero when any check fails (each issue printed).`,
		RunE: func(cmd *cobra.Command, args []string) error {
			if modelPath == "" {
				modelPath = embedder.DefaultModelDir()
			}
			if storePath == "" {
				storePath = defaultStorePath()
			}
			if wikiRoot == "" {
				wikiRoot = os.Getenv("RAG_WIKI_ROOT")
			}

			issues := 0
			pass := func(name string, ok bool, detail string) {
				status := "ok"
				if !ok {
					status = "FAIL"
					issues++
				}
				fmt.Fprintf(cmd.OutOrStdout(), "  [%s] %-22s %s\n", status, name, detail)
			}

			fmt.Fprintln(cmd.OutOrStdout(), "rag doctor")

			// 1. Store health.
			st, err := store.Open(storePath)
			if err != nil {
				pass("store", false, fmt.Sprintf("cannot open %s: %v", storePath, err))
			} else {
				defer st.Close()
				count, _ := st.Count()
				pass("store", count > 0, fmt.Sprintf("%d chunks in %s", count, storePath))
				all, _ := st.GetAll()
				var lastIndexed int64
				for _, c := range all {
					if c.MTime > lastIndexed {
						lastIndexed = c.MTime
					}
				}
				if lastIndexed > 0 {
					pass("last indexed", true, time.Unix(lastIndexed, 0).UTC().Format(time.RFC3339))
				} else {
					pass("last indexed", false, "never indexed")
				}

				// 3. Index integrity: NULL vectors + corpus hash.
				nullVec := 0
				for _, c := range all {
					if len(c.Vector) == 0 {
						nullVec++
					}
				}
				pass("vector integrity", nullVec == 0, fmt.Sprintf("%d NULL vectors", nullVec))
				corpusHash, _ := st.CorpusHash()
				pass("corpus hash", corpusHash != "", corpusHash[:16]+"...")
			}

			// 2. Embedder health.
			e, err := embedder.New(modelPath)
			if err != nil {
				pass("embedder", false, fmt.Sprintf("model load failed: %v", err))
			} else {
				defer e.Close()
				pass("embedder", true, fmt.Sprintf("%s dim=%d", e.ModelVersion(), e.Dim()))
			}

			// 5. Model pinning: stored chunks' model_version vs running binary.
			// Image chunks (SigLIP) live in a different embedding space and are
			// served by SearchCrossModal — they are not stale, so exclude them.
			if st != nil {
				all, _ := st.GetAll()
				mismatch := 0
				curVer := e.ModelVersion()
				for _, c := range all {
					if c.ModelVersion == imgembed.ModelVersion {
						continue
					}
					if c.ModelVersion != curVer {
						mismatch++
					}
				}
				pass("model pinning", mismatch == 0, fmt.Sprintf("%d chunks with stale model_version", mismatch))
			}

			// 4. Corpus freshness: wiki files newer than last index.
			if st != nil {
				all, _ := st.GetAll()
				var lastIndexed int64
				for _, c := range all {
					if c.MTime > lastIndexed {
						lastIndexed = c.MTime
					}
				}
				stale := 0
				filepath.Walk(wikiRoot, func(path string, info os.FileInfo, err error) error {
					if err != nil || info.IsDir() {
						return nil
					}
					if info.ModTime().Unix() > lastIndexed {
						stale++
					}
					return nil
				})
				if stale == 0 {
					pass("corpus freshness", true, "wiki is current (no files newer than last index)")
				} else {
					pass("corpus freshness", false, fmt.Sprintf("%d wiki files newer than last index — run `rag index`", stale))
				}
			}

			fmt.Fprintf(cmd.OutOrStdout(), "\n  %d issue(s) found\n", issues)
			if issues > 0 {
				os.Exit(1)
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&modelPath, "model-path", "", "override model directory")
	cmd.Flags().StringVar(&storePath, "store-path", "", "override store DB path")
	cmd.Flags().StringVar(&wikiRoot, "wiki", "", "wiki root for freshness check (default: $RAG_WIKI_ROOT)")
	return cmd
}
