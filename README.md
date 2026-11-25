# rag

A self-hosted retrieval system for personal knowledge — wiki, notes, writeups,
and CVE corpora — with in-process embeddings and local vector storage.

Single static Go binary. No daemon, no external services at query time.

## What it indexes

rag sits on top of a few personal knowledge stores and indexes them into one
searchable vector space:

| Corpus | Source |
|---|---|
| **wiki** | your markdown notes (env-configurable root) |
| **claude-mem** | session observations from [`claude-mem`](https://github.com/codex-rs/claude-mem)'s sqlite DB (`~/.claude-mem/claude-mem.db`) |
| **mempalace** | drawers from the MemPalace knowledge graph (`~/.mempalace/palace/chroma.sqlite3`) |
| **writeups** | PATT techniques + payloads |
| **cve** | nuclei-templates `cves.json` |
| **wiki-images** | `![alt](path)` images found in wiki markdown |

`claude-mem` and MemPalace are external projects rag reads from — rag does not
replace them, it makes their content searchable alongside your own notes. Each
corpus carries a trust weight used in federated ranking; results show
per-corpus provenance.

## Features

- **In-process embeddings** — Nomic-embed-text-v1.5 ONNX (768-dim, FP16) via
  onnxruntime. No API calls, no network.
- **Multimodal** — SigLIP base-patch16-224 ONNX for image chunks; cross-modal
  search (text query → image results).
- **Local vector store** — pure-Go sqlite (modernc.org/sqlite), k-NN search
  with model-version drift detection.
- **Markdown-aware chunking** — H2/H3 sections, code-block atomicity, wikilinks,
  deterministic chunk ids, per-file staleness skip.
- **Retrieval eval harness** — P@5, MRR, nDCG@10, Recall@10 against a frozen
  query set.
- **Query logging + feedback** — every query is logged; labels (relevant /
  partial / irrelevant) feed threshold tuning and noise detection.

## Install

Requires Go 1.23+ and a C compiler (onnxruntime_go links against the shared
library).

```sh
go build -o bin/rag ./cmd/rag
```

## Usage

```
rag index <corpus>            Index a corpus into the vector store
rag search <query>            Semantic search over the indexed corpus
rag query <query>             JSON query (machine-readable output)
rag embed <text>              Embed a single string
rag stats                     Corpus / model / phase visibility
rag doctor                    Health check: store, embedder, integrity, freshness
rag eval                      Run the retrieval eval harness
rag cve <cve-id>              Structured CVE lookup
rag dashboard --days N        Daily query aggregation
rag feedback <qid> <label>    Label a logged query
rag autosync                  Auto-label unlabelled queries by score heuristics
rag gate [--json]             Gate readiness for promotion
rag --phase-set <phase>       Set the serving phase
```

Corpus roots are configurable via environment variables (e.g. `RAG_WIKI_ROOT`).

## MCP server

`rag-mcp` exposes the store to coding agents as an MCP server over stdio, so
retrieval is a tool call rather than a shell command an agent has to remember.

```sh
go build -o ~/.local/bin/rag-mcp ./cmd/rag-mcp
```

Register it as `rag` with any MCP client. It exposes one tool:

| tool | arguments | returns |
|---|---|---|
| `rag_search` | `query` (required), `top_k` (1–20, default 5), `corpus` (`all`/`wiki`/`writeups`/`cve`/`claude-mem`/`sessions`) | ranked candidates with source path, section, score and a snippet |

The server is read-only: it never indexes or writes to the store. It shells out
to `rag query`, so it shares the binary's model-version pinning, its logbook and
its behaviour.

**What `all` means.** A default search covers every corpus except `sessions`.
Session transcripts are 39% of the index, duplicate what the wiki already says,
and are already served better by a dedicated session-memory tool; they remain
reachable with `corpus: sessions`.

**When to reach for it.** Conceptual or cross-corpus questions — "what do I know
about X", "have I seen this before" — where the answer could be in notes,
writeups or the CVE corpus. For an exact identifier (a GHSA id, a function name,
a file path) a plain grep is faster and more precise: embeddings rank identifiers
poorly.

## License

## License

MIT
