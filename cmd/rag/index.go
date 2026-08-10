package main

import (
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/spf13/cobra"

	"rag/internal/chunker"
	"rag/internal/embedder"
	"rag/internal/imgembed"
	"rag/internal/store"
)

func newIndexCmd() *cobra.Command {
	var (
		dryRun    bool
		exclude   []string
		modelPath string
		storePath string
		threads   int
	)
	cmd := &cobra.Command{
		Use:   "index [corpus] [dir]",
		Short: "Index a corpus into the vector store",
		Long: `Index a corpus into the local sqlite vector store.

  rag index wiki /path/to/wiki    index markdown files (default corpus)
  rag index claude-mem            index claude-mem observations
  rag index mempalace             index MemPalace drawers
  rag index all                   index all known corpora

For wiki, <dir> defaults to $RAG_WIKI_ROOT.
Chunks are embedded via the in-process ONNX embedder (search_document: prefix).

--dry-run   chunk + print stats, but do not embed or write.
--exclude   skip directories containing this substring (repeatable, wiki only).
--model-path  override the embedder model directory.
--store-path  override the vector store DB path.`,
		Args: cobra.MaximumNArgs(2),
		RunE: func(cmd *cobra.Command, args []string) error {
			if modelPath == "" {
				modelPath = embedder.DefaultModelDir()
			}
			if storePath == "" {
				storePath = defaultStorePath()
			}
			if threads > 0 {
				embedder.SetNumThreads(threads)
			}

			// Parse corpus + root.
			corpus := "wiki"
			root := ""
			switch len(args) {
			case 2:
				corpus, root = args[0], args[1]
			case 1:
				if chunker.ValidCorpus(args[0]) {
					corpus = args[0]
				} else {
					root = args[0]
				}
			}
			if root == "" && corpus == "wiki" {
				root = os.Getenv("RAG_WIKI_ROOT")
			}
			if !chunker.ValidCorpus(corpus) {
				return fmt.Errorf("unknown corpus %q (known: wiki, claude-mem, mempalace, all)", corpus)
			}

			// Gather corpus items.
			corpora := []string{corpus}
			if corpus == "all" {
				corpora = chunker.KnownCorpora
			}
			items := []chunker.CorpusItem{}
			for _, c := range corpora {
				ci, err := chunker.ReadCorpus(c, root)
				if err != nil {
					return fmt.Errorf("read corpus %s: %w", c, err)
				}
				fmt.Fprintf(cmd.OutOrStdout(), "Read %d items from corpus %q\n", len(ci), c)
				items = append(items, ci...)
			}
			if len(items) == 0 {
				return fmt.Errorf("no items found for corpus %q", corpus)
			}

			if dryRun {
				return dryRunIndex(cmd, items)
			}

			st, err := store.Open(storePath)
			if err != nil {
				return fmt.Errorf("open store: %w", err)
			}
			defer st.Close()

			// Staleness map: source -> sha256 of currently-indexed file.
			existing, err := st.FileEntries()
			if err != nil {
				return fmt.Errorf("read existing index: %w", err)
			}
			indexedSHA := map[string]string{}
			for _, fe := range existing {
				indexedSHA[fe.SourcePath] = fe.SHA256
			}

			start := time.Now()
			var newChunks, skippedFiles, changedFiles int

			// Dispatch: wiki-images uses SigLIP image embedder; everything
			// else uses the Nomic text embedder.
			if corpus == "wiki-images" {
				return indexWikiImages(cmd, items, st, indexedSHA, &skippedFiles, &changedFiles, &newChunks, start)
			}

			// Text embedder for all other corpora.
			e, err := embedder.New(modelPath)
			if err != nil {
				return fmt.Errorf("load embedder: %w", err)
			}
			defer e.Close()

			c := chunker.New(chunker.DefaultOptions())

			for _, item := range items {
				// Staleness: skip if unchanged since last index.
				if prev, ok := indexedSHA[item.SourcePath]; ok && prev == item.SHA256 {
					skippedFiles++
					continue
				}
				changedFiles++

				// For wiki, chunk the file; for claude-mem/mempalace, chunk the item text.
				var chunks []chunker.Chunk
				var err error
				if item.Corpus == "wiki" {
					chunks, err = c.ChunkFile(item.SourcePath)
				} else {
					chunks, err = c.ChunkContent([]byte(item.Text), item.SourcePath)
				}
				if err != nil {
					fmt.Fprintf(cmd.ErrOrStderr(), "WARN: chunk %s: %v\n", item.SourcePath, err)
					continue
				}
				// Delete old chunks for this source, then re-insert fresh ones.
				if err := st.DeleteChunksBySource(item.SourcePath); err != nil {
					return fmt.Errorf("delete stale %s: %w", item.SourcePath, err)
				}
				for _, ch := range chunks {
					vec, verr := e.EmbedDocument(ch.Text)
					if verr != nil {
						fmt.Fprintf(cmd.ErrOrStderr(), "WARN: embed %s: %v\n", item.SourcePath, verr)
						continue
					}
					fmJSON, _ := chunker.MarshalFrontmatter(ch.Frontmatter)
					sc := store.Chunk{
						ID:           ch.ID,
						SourcePath:   item.SourcePath,
						Section:      ch.Section,
						ChunkIndex:   ch.ChunkIndex,
						ChunkTotal:   ch.ChunkTotal,
						Text:         ch.Text,
						SHA256:       ch.FileHash,
						MTime:        item.MTime,
						ModelVersion: e.ModelVersion(),
						Frontmatter:  fmJSON,
						LinkedPages:  joinJSON(ch.LinkedPages),
						CodeBlock:    ch.CodeBlock,
						CodeLang:     ch.CodeLang,
						Oversized:    ch.Oversized,
						Vector:       vec,
						SourceCorpus: item.Corpus,
					}
					if err := st.UpsertChunk(sc); err != nil {
						return fmt.Errorf("upsert %s: %w", item.SourcePath, err)
					}
					newChunks++
				}
			}

			corpusHash, _ := st.CorpusHash()
			count, _ := st.Count()
			elapsed := time.Since(start)
			fmt.Fprintf(cmd.OutOrStdout(), "\nIndex complete in %s\n", elapsed.Round(time.Millisecond))
			fmt.Fprintf(cmd.OutOrStdout(), "  files changed : %d\n", changedFiles)
			fmt.Fprintf(cmd.OutOrStdout(), "  files skipped : %d (unchanged)\n", skippedFiles)
			fmt.Fprintf(cmd.OutOrStdout(), "  chunks upserted: %d\n", newChunks)
			fmt.Fprintf(cmd.OutOrStdout(), "  total chunks  : %d\n", count)
			fmt.Fprintf(cmd.OutOrStdout(), "  corpus hash   : %s\n", corpusHash)
			fmt.Fprintf(cmd.OutOrStdout(), "  model version : %s\n", e.ModelVersion())
			return nil
		},
	}
	cmd.Flags().BoolVar(&dryRun, "dry-run", false, "chunk + print stats without embedding/writing (D-04)")
	cmd.Flags().StringSliceVar(&exclude, "exclude", nil, "skip dirs containing this substring (repeatable)")
	cmd.Flags().StringVar(&modelPath, "model-path", "", "override embedder model directory (D-16)")
	cmd.Flags().StringVar(&storePath, "store-path", "", "override vector store DB path")
	cmd.Flags().IntVar(&threads, "threads", 0, "ORT intra-op threads (default 2; raise for throughput)")
	return cmd
}

// dryRunIndex chunks every item and prints aggregate stats without embedding.
func dryRunIndex(cmd *cobra.Command, items []chunker.CorpusItem) error {
	c := chunker.New(chunker.DefaultOptions())
	totalChunks := 0
	oversized := 0
	maxChunks := 0
	var maxFile string
	for _, item := range items {
		var chunks []chunker.Chunk
		var err error
		if item.Corpus == "wiki" {
			chunks, err = c.ChunkFile(item.SourcePath)
		} else {
			chunks, err = c.ChunkContent([]byte(item.Text), item.SourcePath)
		}
		if err != nil {
			fmt.Fprintf(cmd.ErrOrStderr(), "WARN: %s: %v\n", item.SourcePath, err)
			continue
		}
		totalChunks += len(chunks)
		for _, ch := range chunks {
			if ch.Oversized {
				oversized++
			}
		}
		if len(chunks) > maxChunks {
			maxChunks = len(chunks)
			maxFile = item.SourcePath
		}
	}
	fmt.Fprintf(cmd.OutOrStdout(), "DRY RUN (no embedding, no writes)\n")
	fmt.Fprintf(cmd.OutOrStdout(), "  items       : %d\n", len(items))
	fmt.Fprintf(cmd.OutOrStdout(), "  total chunks: %d\n", totalChunks)
	fmt.Fprintf(cmd.OutOrStdout(), "  oversized   : %d\n", oversized)
	if len(items) > 0 {
		fmt.Fprintf(cmd.OutOrStdout(), "  avg chunks/item: %.1f\n", float64(totalChunks)/float64(len(items)))
		fmt.Fprintf(cmd.OutOrStdout(), "  max chunks  : %d (%s)\n", maxChunks, filepath.Base(maxFile))
	}
	return nil
}

// fileSHA256 returns the lowercase hex SHA-256 of a file's contents.
func fileSHA256(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	return sha256HexStr(data), nil
}

// defaultStorePath returns ~/.local/share/rag/store.db.
func defaultStorePath() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, ".local", "share", "rag", "store.db")
	}
	return filepath.Join(".local", "share", "rag", "store.db")
}

// indexWikiImages embeds images via SigLIP and stores them as wiki-images corpus.
func indexWikiImages(cmd *cobra.Command, items []chunker.CorpusItem, st *store.Store,
	indexedSHA map[string]string, skippedFiles, changedFiles, newChunks *int, start time.Time) error {

	// Load SigLIP image embedder.
	ie, err := imgembed.New(imgembed.DefaultModelDir())
	if err != nil {
		return fmt.Errorf("load SigLIP embedder: %w", err)
	}
	defer ie.Close()

	for _, item := range items {
		// Staleness check.
		if prev, ok := indexedSHA[item.SourcePath]; ok && prev == item.SHA256 {
			*skippedFiles++
			continue
		}
		*changedFiles++

		// Embed image.
		vec, verr := ie.EmbedImage(item.SourcePath)
		if verr != nil {
			fmt.Fprintf(cmd.ErrOrStderr(), "WARN: embed image %s: %v\n", item.SourcePath, verr)
			continue
		}

		// Delete old chunks for this source, then upsert.
		if err := st.DeleteChunksBySource(item.SourcePath); err != nil {
			return fmt.Errorf("delete stale %s: %w", item.SourcePath, err)
		}

		// Create a chunk for the image (one chunk per image).
		ch := store.Chunk{
			ID:           sha256HexStr([]byte(item.SourcePath)) + "-img",
			SourcePath:   item.SourcePath,
			Section:      "",
			ChunkIndex:   0,
			ChunkTotal:   1,
			Text:         item.Text,
			SHA256:       item.SHA256,
			MTime:        item.MTime,
			ModelVersion: ie.ModelVersion(),
			Vector:       vec,
			SourceCorpus: "wiki-images",
		}
		if err := st.UpsertChunk(ch); err != nil {
			return fmt.Errorf("upsert image %s: %w", item.SourcePath, err)
		}
		*newChunks++
	}

	corpusHash, _ := st.CorpusHash("wiki-images")
	count, _ := st.Count()
	elapsed := time.Since(start)
	fmt.Fprintf(cmd.OutOrStdout(), "\nImage index complete in %s\n", elapsed.Round(time.Millisecond))
	fmt.Fprintf(cmd.OutOrStdout(), "  images changed: %d\n", *changedFiles)
	fmt.Fprintf(cmd.OutOrStdout(), "  images skipped: %d (unchanged)\n", *skippedFiles)
	fmt.Fprintf(cmd.OutOrStdout(), "  images indexed: %d\n", *newChunks)
	fmt.Fprintf(cmd.OutOrStdout(), "  total chunks  : %d\n", count)
	fmt.Fprintf(cmd.OutOrStdout(), "  corpus hash   : %s\n", corpusHash)
	fmt.Fprintf(cmd.OutOrStdout(), "  model version : %s\n", ie.ModelVersion())
	return nil
}
