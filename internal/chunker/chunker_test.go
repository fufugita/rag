package chunker

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFrontmatterParsedAndStripped(t *testing.T) {
	content := []byte(`---
type: meta
status: active
tags: [one, two]
---
# Title

Body text here.
`)
	c := New(DefaultOptions())
	chunks, err := c.ChunkContent(content, "/tmp/test.md")
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) == 0 {
		t.Fatal("no chunks")
	}
	// Frontmatter must be attached, not embedded in text.
	if chunks[0].Frontmatter["type"] != "meta" {
		t.Errorf("frontmatter type = %v, want meta", chunks[0].Frontmatter["type"])
	}
	if strings.Contains(chunks[0].Text, "---") || strings.Contains(chunks[0].Text, "type: meta") {
		t.Errorf("frontmatter leaked into chunk text:\n%s", chunks[0].Text)
	}
	if !strings.Contains(chunks[0].Text, "Body text here.") {
		t.Errorf("body text missing from chunk: %q", chunks[0].Text)
	}
}

func TestSectionsSplitAtH2H3(t *testing.T) {
	content := []byte(`# Doc

Preamble.

## Section One

Content one.

### Sub One

Sub content.

## Section Two

Content two.
`)
	c := New(DefaultOptions())
	chunks, err := c.ChunkContent(content, "/tmp/test.md")
	if err != nil {
		t.Fatal(err)
	}
	// Expect: preamble, Section One (+Sub One), Section Two — but Sub One merges
	// into Section One's chunk if small. Minimum: 3 chunks (preamble, sec1, sec2).
	if len(chunks) < 3 {
		t.Fatalf("want >= 3 chunks, got %d", len(chunks))
	}
	var sections []string
	for _, ch := range chunks {
		sections = append(sections, ch.Section)
	}
	joined := strings.Join(sections, "|")
	if !strings.Contains(joined, "Section One") || !strings.Contains(joined, "Section Two") {
		t.Errorf("missing section headings in %q", joined)
	}
}

func TestDeterministicIDs(t *testing.T) {
	content := []byte("## A\n\nfoo\n\n## B\n\nbar\n")
	c := New(DefaultOptions())
	a, _ := c.ChunkContent(content, "/tmp/test.md")
	b, _ := c.ChunkContent(content, "/tmp/test.md")
	if len(a) != len(b) {
		t.Fatalf("chunk count differs: %d vs %d", len(a), len(b))
	}
	for i := range a {
		if a[i].ID != b[i].ID {
			t.Errorf("chunk %d ID differs: %q vs %q", i, a[i].ID, b[i].ID)
		}
	}
	// Also verify ChunkFile sets FileHash.
	f, _ := os.CreateTemp("", "chunk-test-*.md")
	defer os.Remove(f.Name())
	f.WriteString("content")
	f.Close()
	chunks, err := c.ChunkFile(f.Name())
	if err != nil {
		t.Fatal(err)
	}
	for _, ch := range chunks {
		if len(ch.FileHash) != 64 {
			t.Errorf("FileHash = %q, want 64 hex chars", ch.FileHash)
		}
		if ch.ChunkTotal != len(chunks) {
			t.Errorf("ChunkTotal = %d, want %d", ch.ChunkTotal, len(chunks))
		}
	}
}

func TestCodeBlocksAtomic(t *testing.T) {
	content := []byte(`## Code

Before.

` + "```python\nline1\nline2\nline3\nline4\nline5\n```" + `

After.
`)
	c := New(DefaultOptions())
	chunks, err := c.ChunkContent(content, "/tmp/test.md")
	if err != nil {
		t.Fatal(err)
	}
	// The code block must appear whole in exactly one chunk.
	all := ""
	for _, ch := range chunks {
		all += ch.Text + "\n"
	}
	if !strings.Contains(all, "line1\nline2\nline3\nline4\nline5") {
		t.Errorf("code block split across chunks:\n%s", all)
	}
}

func TestWikilinksExtracted(t *testing.T) {
	content := []byte("See [[nmap]] and [[pentest report|Report]] and ![[image.png]]\n")
	c := New(DefaultOptions())
	chunks, err := c.ChunkContent(content, "/tmp/test.md")
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) == 0 {
		t.Fatal("no chunks")
	}
	links := chunks[0].LinkedPages
	got := strings.Join(links, ",")
	if !strings.Contains(got, "nmap") {
		t.Errorf("missing nmap link, got %q", got)
	}
	if !strings.Contains(got, "pentest report") {
		t.Errorf("missing pentest report link, got %q", got)
	}
	// Embed placeholder must be in text.
	if !strings.Contains(chunks[0].Text, "[embedded: image.png]") {
		t.Errorf("embed not normalized: %q", chunks[0].Text)
	}
}

func TestOversizedSectionSplit(t *testing.T) {
	// Build a section long enough to exceed MaxTokens (800 tokens ≈ 3200 bytes).
	long := "## Long Section\n\n" + strings.Repeat("This is a long paragraph with plenty of words to push it over the limit. ", 200)
	c := New(DefaultOptions())
	chunks, err := c.ChunkContent([]byte(long), "/tmp/test.md")
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) < 2 {
		t.Fatalf("want >= 2 chunks for oversized section, got %d", len(chunks))
	}
	// No single chunk should exceed MaxBytes (unless a code block / single paragraph).
	for _, ch := range chunks {
		if len(ch.Text) > c.opts.MaxBytes+500 {
			t.Errorf("chunk %d too big: %d bytes (max ~%d)", ch.ChunkIndex, len(ch.Text), c.opts.MaxBytes)
		}
	}
}

func TestNoHeadingSingleChunk(t *testing.T) {
	c := New(DefaultOptions())
	chunks, err := c.ChunkContent([]byte("Just a paragraph, no headings.\n"), "/tmp/test.md")
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 1 {
		t.Fatalf("want 1 chunk, got %d", len(chunks))
	}
	if chunks[0].Section != "" {
		t.Errorf("preamble section should be empty, got %q", chunks[0].Section)
	}
}

func TestWalkMarkdownFiles(t *testing.T) {
	dir := t.TempDir()
	os.MkdirAll(filepath.Join(dir, ".hidden"), 0755)
	os.MkdirAll(filepath.Join(dir, "ok"), 0755)
	os.WriteFile(filepath.Join(dir, "a.md"), []byte("a"), 0644)
	os.WriteFile(filepath.Join(dir, "b.txt"), []byte("b"), 0644)
	os.WriteFile(filepath.Join(dir, ".hidden", "h.md"), []byte("h"), 0644)
	os.WriteFile(filepath.Join(dir, "ok", "c.md"), []byte("c"), 0644)
	files, err := WalkMarkdownFiles(dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 2 {
		t.Fatalf("want 2 .md files (skip .hidden), got %v", files)
	}
	// With exclude pattern.
	files2, _ := WalkMarkdownFiles(dir, []string{"ok"})
	if len(files2) != 1 {
		t.Fatalf("with exclude, want 1 file, got %v", files2)
	}
}

// TestEmptyHeadingDoesNotPanic covers an ATX heading with no text. goldmark
// parses "## " into a Heading with zero line segments, and the section splitter
// called Lines().At(0) unconditionally — an index-out-of-range panic that
// aborted the whole index run on the first file containing one. Seen against
// the sessions corpus on 2026-11-26.
func TestEmptyHeadingDoesNotPanic(t *testing.T) {
	c := New(Options{})
	for _, in := range []string{
		"## \n\ntext",
		"##\n\ntext",
		"##\t\n\nbody",
		"### \n",
		"# Title\n\n## \n\nbody under empty heading\n",
	} {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("ChunkContent(%q) panicked: %v", in, r)
				}
			}()
			if _, err := c.ChunkContent([]byte(in), "x.md"); err != nil {
				t.Errorf("ChunkContent(%q): %v", in, err)
			}
		}()
	}
}
