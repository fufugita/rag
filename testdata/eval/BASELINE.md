# Retrieval baseline — measured, not remembered

Any change to retrieval must be re-measured against these numbers and the new
figures committed here. A number that is not in this file does not exist.

## How to reproduce

```sh
# index snapshot (do not measure against a live index that keeps changing)
cp ~/.local/share/rag/store.db /tmp/eval.db

# vector-only (baseline)
RAG_HYBRID=0 or unset: go run ./cmd/rag eval --set default --store-path /tmp/eval.db

# hybrid
RAG_HYBRID=1 go run ./cmd/rag eval --set default --store-path /tmp/eval.db
```

Eval set: `testdata/eval/default.jsonl` (a committed copy — the live file at
`~/.local/share/rag/eval/default.jsonl` may drift).
Index: 24,705 chunks. Model: nomic-embed-text-v1.5@onnx-fp16.
Recorded 2026-11-25.

## default set (20 queries, topic-labelled, `expected_chunk_ids: null`)

| config | P@5 | MRR | nDCG@10 | Recall@10 |
|---|---|---|---|---|
| vector-only (baseline) | 0.490 | 0.840 | 0.624 | 0.642 |
| hybrid, all queries | 0.440 | 0.771 | 0.536 | 0.550 |
| hybrid, lexical x0.25 | 0.470 | 0.828 | 0.596 | 0.625 |
| **hybrid, identifier routing** | **0.490** | **0.840** | **0.624** | **0.642** |

## What each row means

- **hybrid, all queries** — the naive version. Rejected: every metric worse.
  The lexical list rewards word overlap, and this corpus has 9,606 session
  chunks (39%) plus 933 `_index.md`/`README.md` pages that overlap words with
  almost any prose query.
- **identifier routing** — the shipped configuration. Prose takes the vector
  path byte-for-byte; only identifier-shaped queries fuse. Identical to
  baseline, so no regression.

## The limit of this measurement

The set labels by **topic**, not by chunk: every row has
`expected_chunk_ids: null` and only `expected_sources`. So it can prove that
hybrid does no harm, and it **cannot** prove that hybrid helps an identifier
query — there are no identifier queries in it to score.

That claim is open. To close it, add 10–15 identifier queries with
chunk-level labels (`rag eval --init` scaffolds the file; labelling is manual
and must be done by reading the pages, not by grepping the index for the
query token — doing the latter makes the test circular).

## Gate for future changes

A retrieval change lands only if:
1. `go build ./...` and `go test ./internal/...` pass;
2. this eval is re-run and re-recorded;
3. no metric on the default set drops below its baseline value.
