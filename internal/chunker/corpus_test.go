package chunker

import (
	"database/sql"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReadCorpusWiki(t *testing.T) {
	dir := t.TempDir()
	os.MkdirAll(filepath.Join(dir, "sub"), 0755)
	os.WriteFile(filepath.Join(dir, "a.md"), []byte("# A\n\nbody"), 0644)
	os.WriteFile(filepath.Join(dir, "sub", "b.md"), []byte("# B"), 0644)
	items, err := ReadCorpus("wiki", dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 2 {
		t.Fatalf("wiki items = %d, want 2", len(items))
	}
	for _, it := range items {
		if it.Corpus != "wiki" {
			t.Errorf("corpus = %q, want wiki", it.Corpus)
		}
		if it.SHA256 == "" {
			t.Error("missing sha256")
		}
	}
}

func TestReadCorpusUnknown(t *testing.T) {
	if _, err := ReadCorpus("nope", ""); err == nil {
		t.Fatal("unknown corpus should error")
	}
}

func TestValidCorpus(t *testing.T) {
	for _, c := range KnownCorpora {
		if !ValidCorpus(c) {
			t.Errorf("ValidCorpus(%q) = false", c)
		}
	}
	if ValidCorpus("nope") {
		t.Error("ValidCorpus(nope) = true")
	}
}

func TestParseRFC3339Epoch(t *testing.T) {
	cases := []struct {
		in   string
		want int64
	}{
		{"2026-06-26T05:00:30.156Z", 1782450030},
		{"2026-06-26T05:00:30Z", 1782450030},
		{"", 0},
		{"garbage", 0},
	}
	for _, tc := range cases {
		got := parseRFC3339Epoch(tc.in)
		if tc.want == 0 {
			if got != 0 {
				t.Errorf("parseRFC3339Epoch(%q) = %d, want 0", tc.in, got)
			}
			continue
		}
		if got != tc.want {
			t.Errorf("parseRFC3339Epoch(%q) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

// TestReadCorpusassistantMem skips if claude-mem.db is absent; otherwise reads real data.
func TestReadCorpusassistantMem(t *testing.T) {
	if _, err := os.Stat(claudeMemDBPath()); err != nil {
		t.Skip("claude-mem db not present")
	}
	items, err := ReadCorpus("claude-mem", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(items) == 0 {
		t.Fatal("claude-mem corpus empty")
	}
	for _, it := range items {
		if it.Corpus != "claude-mem" {
			t.Errorf("corpus = %q", it.Corpus)
		}
		if !filepath.IsAbs(it.SourcePath) && it.SourcePath[:len("claude-mem://")] != "claude-mem://" {
			t.Errorf("source path = %q, want claude-mem:// prefix", it.SourcePath)
		}
	}
}

// TestReadCorpusWriteups skips if the PATT corpus is absent; otherwise reads real data.
func TestReadCorpusWriteups(t *testing.T) {
	if _, err := os.Stat(writeupsCorpusPath()); err != nil {
		t.Skip("writeups corpus not present")
	}
	items, err := ReadCorpus("writeups", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(items) == 0 {
		t.Fatal("writeups corpus empty")
	}
	for _, it := range items {
		if it.Corpus != "writeups" {
			t.Errorf("corpus = %q", it.Corpus)
		}
		if !strings.HasPrefix(it.SourcePath, "writeups://") {
			t.Errorf("source path = %q, want writeups:// prefix", it.SourcePath)
		}
		if it.SHA256 == "" {
			t.Error("missing sha256")
		}
	}
}

// TestReadCorpusCVE skips if nuclei cves.json is absent; otherwise reads real data.
func TestReadCorpusCVE(t *testing.T) {
	if _, err := os.Stat(nucleiCVEsPath()); err != nil {
		t.Skip("nuclei cves.json not present")
	}
	items, err := ReadCorpus("cve", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(items) < 1000 {
		t.Fatalf("cve corpus too small: %d items (want >= 1000)", len(items))
	}
	for _, it := range items[:5] {
		if it.Corpus != "cve" {
			t.Errorf("corpus = %q", it.Corpus)
		}
		if !strings.HasPrefix(it.SourcePath, "cve://") {
			t.Errorf("source path = %q, want cve:// prefix", it.SourcePath)
		}
	}
}

// TestReadCorpusMemPalace skips if the palace DB is absent; otherwise reads real data.
func TestReadCorpusMemPalace(t *testing.T) {
	if _, err := os.Stat(memPalacePath()); err != nil {
		t.Skip("mempalace palace not present")
	}
	items, err := ReadCorpus("mempalace", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(items) == 0 {
		t.Fatal("mempalace corpus empty")
	}
	for _, it := range items {
		if it.Corpus != "mempalace" {
			t.Errorf("corpus = %q", it.Corpus)
		}
	}
}

// TestReadCorpusassistantMemComposition builds a synthetic claude-mem DB with
// every field-combination fixture and asserts the FIX A rev2 composition
// rules: narrative primary, facts appended when both present, text as legacy
// fallback only, title as prefix only (never a body source).
// Gate required by the 2026-10-13 cross-review (GPT) before T6 promotion.
func TestReadCorpusassistantMemComposition(t *testing.T) {
	dir := t.TempDir()
	// claudeMemDBPath() resolves to $HOME/.claude-mem/claude-mem.db
	if err := os.MkdirAll(filepath.Join(dir, ".claude-mem"), 0755); err != nil {
		t.Fatal(err)
	}
	dbPath := filepath.Join(dir, ".claude-mem", "claude-mem.db")
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	schema := `CREATE TABLE observations (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		project TEXT NOT NULL,
		text TEXT, type TEXT NOT NULL, title TEXT, subtitle TEXT,
		facts TEXT, narrative TEXT,
		created_at TEXT NOT NULL,
		created_at_epoch INTEGER NOT NULL)`
	if _, err := db.Exec(schema); err != nil {
		t.Fatal(err)
	}
	fixtures := []struct {
		name      string
		title     string
		narrative string
		facts     string
		text      string
		wantBody  string // expected body BEFORE title prefix
	}{
		// F1: narrative + facts both present -> facts appended (52,900 rows in prod)
		{"narr+facts", "T1", "the narrative", `["fact-a","fact-b"]`, "", "the narrative\n\n[\"fact-a\",\"fact-b\"]"},
		// F2: narrative only
		{"narr-only", "T2", "just narrative", "", "", "just narrative"},
		// F3: facts only (no narrative)
		{"facts-only", "T3", "", `["only-fact"]`, "", `["only-fact"]`},
		// F4: legacy text body, empty narrative/facts, nonempty title.
		// rev1 COALESCE(title,...) masked this body; rev2 must surface text.
		{"legacy-text-with-title", "Session: x", "", "", "the real legacy body", "the real legacy body"},
		// F5: legacy text body, no title at all
		{"legacy-text-no-title", "", "", "", "untitled legacy", "untitled legacy"},
		// F6: everything empty -> must be EXCLUDED (no zero-content items)
		{"all-empty", "", "", "", "", ""},
		// F7: title-ONLY row (no narrative/facts/text). POLICY: indexed —
		// titles are substantive one-line summaries (verified in production
		// data); a bare title is still recallable signal. Distinct from F6.
		// Production DB currently has ZERO such rows; this defines future
		// behavior explicitly. (Cross-review request #4, 2026-10-13.)
		{"title-only", "A meaningful one-line summary", "", "", "", "A meaningful one-line summary"},
	}
	for _, f := range fixtures {
		if _, err := db.Exec(`INSERT INTO observations (project, text, type, title, facts, narrative, created_at, created_at_epoch)
			VALUES (?, ?, 'manual', ?, ?, ?, '2026-10-13T00:00:00Z', 0)`,
			"testproj", f.text, f.title, f.facts, f.narrative); err != nil {
			t.Fatal(err)
		}
	}
	db.Close()

	// Point the reader at the synthetic DB via HOME override.
	oldHome := os.Getenv("HOME")
	os.Setenv("HOME", dir)
	defer os.Setenv("HOME", oldHome)

	items, err := ReadCorpus("claude-mem", "")
	if err != nil {
		t.Fatal(err)
	}
	byTitle := map[string]CorpusItem{}
	for _, it := range items {
		// first line of Text is the title prefix when a title exists
		firstLine := strings.SplitN(it.Text, "\n", 2)[0]
		byTitle[firstLine] = it
	}
	for _, f := range fixtures {
		if f.name == "all-empty" {
			continue
		}
		var got CorpusItem
		var found bool
		for _, it := range items {
			if strings.Contains(it.Text, f.wantBody) {
				got, found = it, true
				break
			}
		}
		if !found {
			t.Errorf("%s: body %q not found in any item", f.name, f.wantBody)
			continue
		}
		// body must appear; and for F4 the title must NOT have replaced the body
		if f.name == "legacy-text-with-title" {
			if !strings.Contains(got.Text, "the real legacy body") {
				t.Errorf("F4 legacy body masked — got: %q", got.Text)
			}
			if !strings.HasPrefix(got.Text, "Session: x") {
				t.Errorf("F4 title prefix missing — got: %q", got.Text)
			}
		}
		if f.name == "narr+facts" {
			if !strings.Contains(got.Text, "the narrative") || !strings.Contains(got.Text, "fact-a") {
				t.Errorf("F1 narrative+facts composition lost a field — got: %q", got.Text)
			}
		}
	}
	// F6: all-empty must not produce an item
	for _, it := range items {
		if strings.TrimSpace(it.Text) == "" {
			t.Error("F6: empty-content item was indexed")
		}
	}
	// 6 fixtures with content (incl. title-only), 1 excluded
	if len(items) != 6 {
		t.Errorf("items = %d, want 6 (all-empty excluded)", len(items))
	}
}

// The refresh script passes the converted dump's directory directly, and an
// earlier version of this reader ignored that argument in favour of
// RAG_WIKI_ROOT — indexing an empty directory while reporting success.
func TestReadExternalCVEsCorpus_ArgumentWins(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "GHSA-test.md"), []byte("# Advisory\nbody text"), 0o644); err != nil {
		t.Fatal(err)
	}
	// A wiki root that would point somewhere else entirely.
	t.Setenv("RAG_WIKI_ROOT", t.TempDir())

	items, err := ReadCorpusWithExcludes("external-cves", dir, nil)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(items) != 1 {
		t.Fatalf("the directory argument must be used, got %d items", len(items))
	}
	if items[0].Corpus != "external-cves" {
		t.Fatalf("corpus = %q, want external-cves (it must not merge into wiki)", items[0].Corpus)
	}
}

// Falling back to <wiki>/concepts/external-cves when no directory is given.
func TestReadExternalCVEsCorpus_FallsBackToWikiRoot(t *testing.T) {
	wiki := t.TempDir()
	dir := filepath.Join(wiki, "concepts", "external-cves")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "CVE-2026-1.md"), []byte("# cve"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("RAG_WIKI_ROOT", wiki)
	t.Setenv("RAG_EXTERNAL_CVES_ROOT", "")

	items, err := ReadCorpusWithExcludes("external-cves", "", nil)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(items) != 1 {
		t.Fatalf("expected the concept-dir fallback to find 1 item, got %d", len(items))
	}
}

// Before the first refresh the directory does not exist. That is a normal
// state, not an error — an error here would fail `index all` on a fresh host.
func TestReadExternalCVEsCorpus_MissingDirIsEmptyNotError(t *testing.T) {
	t.Setenv("RAG_WIKI_ROOT", t.TempDir())
	items, err := ReadCorpusWithExcludes("external-cves", "", nil)
	if err != nil {
		t.Fatalf("a missing feed directory must not be an error: %v", err)
	}
	if len(items) != 0 {
		t.Fatalf("expected 0 items, got %d", len(items))
	}
}

// A manual `rag index all` passes no --exclude, while the daily cron names
// graphify-out and external-cves explicitly. Without defaults the two produced
// different indexes from the same vault — the full reindex pulled 5,767 feed
// advisories into `wiki` at its 1.0 trust weight, which is the 2026-09-20
// regression the cron comments warn about.
func TestReadWikiCorpus_ExcludesGeneratedArtifactsByDefault(t *testing.T) {
	root := t.TempDir()
	write := func(rel string) {
		full := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte("# page\nbody"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("notes/keep.md")
	write("concepts/external-cves/CVE-2026-1.md")
	write("graphify-out/GRAPH_REPORT.md")

	items, err := ReadCorpusWithExcludes("wiki", root, nil)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(items) != 1 {
		paths := make([]string, len(items))
		for i, it := range items {
			paths[i] = it.SourcePath
		}
		t.Fatalf("want only the authored page, got %d: %v", len(items), paths)
	}
	if !strings.HasSuffix(items[0].SourcePath, "notes/keep.md") {
		t.Fatalf("wrong file kept: %s", items[0].SourcePath)
	}
}
