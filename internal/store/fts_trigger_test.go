package store

import (
	"path/filepath"
	"testing"
)

// The FTS index is external-content: it reads `chunks` through content= and
// stores no copy of the text. That makes the triggers load-bearing rather
// than an optimisation — a plain write to `chunks` does not touch the index,
// so without them a search answers with text that no longer exists.
//
// These tests exist because a stale index is silent: it returns rows, scores
// are plausible, and nothing errors. The only way to catch it is to assert
// the index follows every write shape.

func newTestStore(t *testing.T) *Store {
	t.Helper()
	st, err := Open(filepath.Join(t.TempDir(), "store.db"))
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	t.Cleanup(func() { st.Close() })
	return st
}

func chunk(id, text string) Chunk {
	return Chunk{
		ID: id, SourcePath: "/x/" + id + ".md", Section: "H2: S",
		ChunkIndex: 0, ChunkTotal: 1, Text: text,
		SHA256: "h" + id, MTime: 1, ModelVersion: "test",
		Vector: []float32{1, 0}, SourceCorpus: "wiki",
	}
}

// lexicalIDs runs the lexical half and returns the chunk IDs it found.
func lexicalIDs(t *testing.T, st *Store, q string) []string {
	t.Helper()
	hits, err := st.searchLexical(q, 10, nil)
	if err != nil {
		t.Fatalf("lexical(%q): %v", q, err)
	}
	out := make([]string, len(hits))
	for i, h := range hits {
		out[i] = h.Chunk.ID
	}
	return out
}

func hasID(ids []string, want string) bool {
	for _, id := range ids {
		if id == want {
			return true
		}
	}
	return false
}

// An inserted chunk must be findable by its own text.
func TestFTSTrigger_Insert(t *testing.T) {
	st := newTestStore(t)
	if err := st.UpsertChunk(chunk("a", "zebracorn unique-marker")); err != nil {
		t.Fatalf("upsert: %v", err)
	}
	if ids := lexicalIDs(t, st, "zebracorn"); !hasID(ids, "a") {
		t.Fatalf("insert did not reach the FTS index; got %v", ids)
	}
}

// Upserting new text for an existing id must replace what is searchable —
// the old text must stop matching, not merely stop ranking first.
func TestFTSTrigger_UpdateReplacesText(t *testing.T) {
	st := newTestStore(t)
	if err := st.UpsertChunk(chunk("a", "zebracorn old-marker")); err != nil {
		t.Fatalf("upsert: %v", err)
	}
	if err := st.UpsertChunk(chunk("a", "quokkaquill new-marker")); err != nil {
		t.Fatalf("re-upsert: %v", err)
	}
	if ids := lexicalIDs(t, st, "quokkaquill"); !hasID(ids, "a") {
		t.Fatalf("new text not searchable after update; got %v", ids)
	}
	if ids := lexicalIDs(t, st, "zebracorn"); hasID(ids, "a") {
		t.Fatalf("old text still searchable after update (stale index); got %v", ids)
	}
}

// A deleted chunk must vanish from the index, or a search returns an ID the
// store can no longer join to.
func TestFTSTrigger_Delete(t *testing.T) {
	st := newTestStore(t)
	if err := st.UpsertChunk(chunk("a", "zebracorn marker")); err != nil {
		t.Fatalf("upsert: %v", err)
	}
	if err := st.DeleteChunksBySource("/x/a.md"); err != nil {
		t.Fatalf("delete: %v", err)
	}
	if ids := lexicalIDs(t, st, "zebracorn"); hasID(ids, "a") {
		t.Fatalf("deleted chunk still in the FTS index; got %v", ids)
	}
}

// A chunk written before the FTS table existed must still be findable: that
// is what the rebuild-on-migrate backfill is for.
func TestFTS_BackfillOnMigrate(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "store.db")

	st, err := Open(path)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	if err := st.UpsertChunk(chunk("a", "zebracorn marker")); err != nil {
		t.Fatalf("upsert: %v", err)
	}
	st.Close()

	// Simulate a DB whose FTS index was never populated (older binary, or a
	// crashed backfill): empty the index out from under the triggers.
	st2, err := Open(path)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	if _, err := st2.db.Exec(`INSERT INTO chunks_fts(chunks_fts) VALUES ('delete-all')`); err != nil {
		t.Fatalf("clear fts: %v", err)
	}
	if ids := lexicalIDs(t, st2, "zebracorn"); hasID(ids, "a") {
		t.Fatalf("precondition: index should be empty, got %v", ids)
	}
	st2.Close()

	// Reopening runs migrate, which rebuilds. The row must come back.
	st3, err := Open(path)
	if err != nil {
		t.Fatalf("second reopen: %v", err)
	}
	defer st3.Close()
	if ids := lexicalIDs(t, st3, "zebracorn"); !hasID(ids, "a") {
		t.Fatalf("migrate did not rebuild the FTS index; got %v", ids)
	}
}
