package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/spf13/cobra"

	"rag/internal/chunker"
	"rag/internal/embedder"
	"rag/internal/imgembed"
	"rag/internal/store"
)

func newIndexCmd() *cobra.Command {
	var (
		dryRun     bool
		exclude    []string
		modelPath  string
		storePath  string
		threads    int
		poolSize   int
		embedTrace bool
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
            graphify-out and external-cves are always skipped in the wiki walk,
            so a full reindex matches the daily job; passing them again is a
            no-op.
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
				// "all" is a corpus selector, not a known corpus, so it has to
				// be named here — otherwise it falls through to the root branch
				// and every corpus is walked with root="all", failing on the
				// first one with `lstat all: no such file or directory`.
				if chunker.ValidCorpus(args[0]) || args[0] == "all" {
					corpus = args[0]
				} else {
					root = args[0]
				}
			}
			// A root passed alongside "all" cannot apply to a corpus whose
			// files live elsewhere (claude-mem reads a database, cve reads a
			// nuclei template dump), so it is only meaningful for a root-based
			// corpus. Applied per-corpus below instead of to all of them.
			if root != "" && corpus == "all" {
				return fmt.Errorf("index all takes no directory argument; index each corpus separately to set its root")
			}
			if root == "" && corpus == "wiki" {
				root = os.Getenv("RAG_WIKI_ROOT")
			}
			if !chunker.ValidCorpus(corpus) && corpus != "all" {
				return fmt.Errorf("unknown corpus %q (known: %v, all)", corpus, chunker.KnownCorpora)
			}
			// A root only applies to the corpus it was given for, so "all"
			// starts from an empty one and each corpus resolves its own source.
			perCorpusRoot := root
			if corpus == "all" {
				perCorpusRoot = ""
			}

			// Gather corpus items.
			corpora := []string{corpus}
			if corpus == "all" {
				corpora = chunker.KnownCorpora
			}
			items := []chunker.CorpusItem{}
			for _, c := range corpora {
				ci, err := chunker.ReadCorpusWithExcludes(c, perCorpusRoot, exclude)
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
			indexedCount := map[string]int{} // chunk_total the file claimed
			indexedRows := map[string]int{}  // chunk rows actually present
			for _, fe := range existing {
				indexedSHA[fe.SourcePath] = fe.SHA256
				indexedCount[fe.SourcePath] = fe.ChunkTotal
				indexedRows[fe.SourcePath] = fe.Rows
			}

			start := time.Now()
			var newChunks, skippedFiles, changedFiles int
			var failedFiles, failedChunks int

			// Dispatch: wiki-images uses SigLIP image embedder; everything
			// else uses the Nomic text embedder.
			if corpus == "wiki-images" {
				return indexWikiImages(cmd, items, st, indexedSHA, &skippedFiles, &changedFiles, &newChunks, start)
			}

			// Text embedder for all other corpora. A pool of independent
			// sessions: indexing is serial per session, and a single 4-thread
			// session leaves a 16-core box mostly idle. Each worker owns its own
			// session; the ONNX env stays process-global and init-once.
			// Measured (337-chunk file, 16 cores): workers=4 x threads=2 is the
			// sweet spot — 50.5s vs 74.4s serial. More sessions contend on memory
			// bandwidth; wider intra-op threads thrash. Override with --workers.
			//
			// Throughput on a BUSY box (2026-11-25): a full `index all` — 137k
			// chunks, of which ~119k are claude-mem — ran at ~385 chunks/min,
			// roughly 4.5 hours, with the machine at 0% idle and load 24. That
			// figure is contention, not embedder cost: the same embed measured
			// 398ms while saturated against the ~16ms embedder.go quotes for an
			// idle box. Indexing does not cohabit well with a working session;
			// prefer the nightly per-corpus jobs, or run a full reindex when the
			// machine is otherwise quiet.
			// Default 2, not 4. Measured 2026-11-26 on a cold writeups index:
			// 2 workers peaked at 2.77GB/220s; 4 workers at 4.90GB/162s — 77%
			// more RSS for 27% less wall. A default of 4 is part of how a full
			// `index all` reached 18.9GB and was OOM-killed on a 30GB box.
			// Raise it with --workers when the machine is idle.
			workers := poolSize
			if workers <= 0 {
				workers = 2
			}
			e, err := embedder.NewPool(modelPath, workers)
			if err != nil {
				return fmt.Errorf("load embedder: %w", err)
			}
			defer e.Close()

			// Files are embedded CONCURRENTLY (one pool session per worker) and
			// written SERIALLY: sqlite has a single writer, and batching writes
			// in the collecting goroutine keeps the existing UpsertChunk path
			// untouched (correctness first; the ordering of writes is irrelevant
			// because each source deletes-then-reinserts as a unit).
			type fileJob struct {
				item   chunker.CorpusItem
				chunks []chunker.Chunk
				vecs   [][]float32
				// embedFailed counts chunks that could not be embedded, and
				// lastEmbedErr keeps the first error for reporting.
				embedFailed  int
				lastEmbedErr error
			}

			// Hoisted out of the per-chunk write loop. Pool.ModelVersion takes a
			// session from the pool's channel, and this loop runs in the
			// collector while every worker is blocked sending to `results`,
			// which the collector is not draining because it is here. Once the
			// workers hold all the sessions, ModelVersion blocked forever
			// waiting for one: a hard deadlock at ~600% CPU, zero writes, no
			// error (2026-11-26, the claude-mem and external-cves runs).
			// The version is invariant for the run.
			modelVersion := e.ModelVersion()

			jobs := make(chan chunker.CorpusItem)
			results := make(chan fileJob, workers)
			var wg sync.WaitGroup
			var mu sync.Mutex // guards counters written by doChange

			doChange := func(item chunker.CorpusItem) {
				mu.Lock()
				changedFiles++
				mu.Unlock()
				c := chunker.New(chunker.DefaultOptions())
				var chunks []chunker.Chunk
				var err error
				if item.Corpus == "wiki" {
					chunks, err = c.ChunkFile(item.SourcePath)
				} else {
					chunks, err = c.ChunkContent([]byte(item.Text), item.SourcePath)
					// ChunkContent can't know the file hash — it only sees the
					// text — so it leaves Chunk.FileHash empty. ChunkFile hashes
					// the bytes it read. Non-wiki corpora take the ChunkContent
					// path, so every chunk they wrote carried sha256="", and the
					// incremental check (real hash vs stored) never matched its
					// own prior output: each run re-chunked and re-embedded every
					// file. The reader already hashed the bytes; use that.
					for i := range chunks {
						chunks[i].FileHash = item.SHA256
					}
				}
				if err != nil {
					fmt.Fprintf(cmd.ErrOrStderr(), "WARN: chunk %s: %v\n", item.SourcePath, err)
					return
				}
				// Chunks of one file embed in PARALLEL across pool sessions —
				// a single changed file (the common incremental case) previously
				// embedded its chunks strictly serially, so pool size never
				// helped the common case at all.
				vecs := make([][]float32, len(chunks))
				tEmb := time.Now()
				idx := make(chan int)
				var ewg sync.WaitGroup
				var failed int
				var failMu sync.Mutex
				var firstErr2 error
				for w := 0; w < workers; w++ {
					ewg.Add(1)
					go func() {
						defer ewg.Done()
						for i := range idx {
							v, verr := e.EmbedDocument(chunks[i].Text)
							if verr != nil {
								fmt.Fprintf(cmd.ErrOrStderr(), "WARN: embed %s: %v\n", item.SourcePath, verr)
								failMu.Lock()
								failed++
								if firstErr2 == nil {
									firstErr2 = verr
								}
								failMu.Unlock()
								continue
							}
							vecs[i] = v
						}
					}()
				}
				for i := range chunks {
					idx <- i
				}
				close(idx)
				ewg.Wait()
				if embedTrace {
					fmt.Fprintf(cmd.ErrOrStderr(), "TRACE embed %s: chunks=%d %s\n",
						item.SourcePath, len(chunks), time.Since(tEmb).Round(time.Millisecond))
				}
				results <- fileJob{item: item, chunks: chunks, vecs: vecs, embedFailed: failed, lastEmbedErr: firstErr2}
			}

			go func() {
				defer close(jobs)
				for _, item := range items {
					if prev, ok := indexedSHA[item.SourcePath]; ok && prev == item.SHA256 {
						// Hash matches, but that alone is not sufficient: a file
						// written before the failed-embed retry existed carries
						// its real hash while chunks are missing from the store,
						// so it would be skipped forever. Each chunk records the
						// file's chunk_total, so if fewer rows exist than that,
						// chunks were lost after being counted — re-index rather
						// than skip. This needs no re-chunking: the damage is
						// visible from the stored rows alone.
						if have, total := indexedRows[item.SourcePath], indexedCount[item.SourcePath]; have < total {
							fmt.Fprintf(cmd.ErrOrStderr(), "WARN: %s holds %d of %d chunks; re-indexing to restore the missing ones\n",
								item.SourcePath, have, total)
						} else {
							mu.Lock()
							skippedFiles++
							mu.Unlock()
							continue
						}
					}
					jobs <- item
				}
			}()
			for i := 0; i < workers; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for item := range jobs {
						doChange(item)
					}
				}()
			}
			go func() { wg.Wait(); close(results) }()

			// On the first write error the collector stops caring, but the
			// producer is still feeding jobs and the workers are still
			// embedding. Leaving the loop with `break` stranded all of them
			// blocked on a channel nobody would read again — and because the
			// embedder's defer Close then ran while workers were mid-embed, the
			// process died on a nil dereference instead of reporting the
			// original error. Draining keeps the shutdown ordered; the work is
			// wasted, which is correct when the store has already failed.
			var firstErr error
			var tWrite time.Duration
			for job := range results {
				if firstErr != nil {
					continue // drain, do not write
				}
				tw := time.Now()
				item := job.item
				if err := st.DeleteChunksBySource(item.SourcePath); err != nil {
					firstErr = fmt.Errorf("delete stale %s: %w", item.SourcePath, err)
					break
				}
				// If any chunk failed to embed, write the file's chunks with a
				// BLANK file hash so the next run retries it. Storing the real
				// hash while a chunk is missing marks the file "unchanged"
				// forever, and the lost chunk is never re-embedded. Observed
				// 2026-11-26: one ONNX error left a 47-chunk file with 46
				// chunks, permanently.
				fileHash := storedFileHash(item.SHA256, job.embedFailed)
				if job.embedFailed > 0 {
					failedFiles++
					failedChunks += job.embedFailed
				}
				for i, ch := range job.chunks {
					vec := job.vecs[i]
					if vec == nil {
						continue // that chunk's embed failed; already warned
					}
					fmJSON, _ := chunker.MarshalFrontmatter(ch.Frontmatter)
					sc := store.Chunk{
						ID:           ch.ID,
						SourcePath:   item.SourcePath,
						Section:      ch.Section,
						ChunkIndex:   ch.ChunkIndex,
						ChunkTotal:   ch.ChunkTotal,
						Text:         ch.Text,
						SHA256:       fileHash,
						MTime:        item.MTime,
						ModelVersion: modelVersion,
						Frontmatter:  fmJSON,
						LinkedPages:  joinJSON(ch.LinkedPages),
						CodeBlock:    ch.CodeBlock,
						CodeLang:     ch.CodeLang,
						Oversized:    ch.Oversized,
						Vector:       vec,
						SourceCorpus: item.Corpus,
					}
					if err := st.UpsertChunk(sc); err != nil {
						firstErr = fmt.Errorf("upsert %s: %w", item.SourcePath, err)
						break
					}
					newChunks++
				}
				tWrite += time.Since(tw)
			}
			if firstErr != nil {
				return firstErr
			}
			if embedTrace {
				fmt.Fprintf(cmd.ErrOrStderr(), "TRACE store-write total: %s\n", tWrite.Round(time.Millisecond))
			}

			// Prune (wiki only): delete chunks for sources under this corpus
			// that the walk no longer sees — deleted files or newly-excluded
			// dirs. Without this, --exclude changes leave stale chunks in the
			// store forever (the external-CVE dump regression: ~13k chunks at
			// trust 1.0 polluting top-k retrieval).
			// Every corpus enumerates its full item list before this point (the
			// sqlite- and JSON-backed ones read all rows; the file-backed ones
			// walk the tree), so anything in the store that wasn't walked is
			// genuinely gone upstream. This was scoped to wiki while the other
			// corpora were newer; the effect was that a CVE dropped from
			// nuclei-templates stayed in the store forever. Measured 2026-11-26:
			// 23 cve chunks for CVEs no longer in cves.json, all with an empty
			// sha256 because they were never re-walked.
			pruned := 0
			{
				walked := map[string]bool{}
				for _, it := range items {
					walked[it.SourcePath] = true
				}
				entries, err := st.FileEntries(corpus)
				if err != nil {
					return fmt.Errorf("prune: read existing entries: %w", err)
				}
				for _, fe := range entries {
					if walked[fe.SourcePath] {
						continue
					}
					if err := st.DeleteChunksBySource(fe.SourcePath); err != nil {
						return fmt.Errorf("prune %s: %w", fe.SourcePath, err)
					}
					pruned++
				}
			}

			corpusHash, _ := st.CorpusHash()
			count, _ := st.Count()
			elapsed := time.Since(start)
			fmt.Fprintf(cmd.OutOrStdout(), "\nIndex complete in %s\n", elapsed.Round(time.Millisecond))
			fmt.Fprintf(cmd.OutOrStdout(), "  files changed : %d\n", changedFiles)
			fmt.Fprintf(cmd.OutOrStdout(), "  files skipped : %d (unchanged)\n", skippedFiles)
			fmt.Fprintf(cmd.OutOrStdout(), "  chunks upserted: %d\n", newChunks)
			if pruned > 0 {
				fmt.Fprintf(cmd.OutOrStdout(), "  sources pruned: %d (no longer walked)\n", pruned)
			}
			if failedFiles > 0 {
				fmt.Fprintf(cmd.OutOrStdout(), "  files with failed embeds: %d (%d chunks); left unhashed and will retry next run\n",
					failedFiles, failedChunks)
			}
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
	cmd.Flags().BoolVar(&embedTrace, "trace-embed", false, "print per-file embed and store timings")
	cmd.Flags().IntVar(&poolSize, "workers", 0, "parallel embed workers, one ORT session each (default: NumCPU/4)")
	return cmd
}

// dryRunIndex chunks every item and prints aggregate stats without embedding.
// storedFileHash decides what hash a file's chunks are written with.
//
// When every chunk embedded, that is the file's real hash and the next run
// skips it. When any chunk failed, it is blank on purpose: the stored hash is
// what the incremental path compares against, so recording the real one while
// a chunk is missing marks the file "unchanged" forever and the chunk is never
// re-embedded. A blank hash never compares equal, so the file is retried on the
// next run. Observed 2026-11-26: one ONNX error left a 47-chunk file holding 46.
func storedFileHash(realHash string, embedFailed int) string {
	if embedFailed > 0 {
		return ""
	}
	return realHash
}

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
