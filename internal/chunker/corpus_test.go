package chunker

import (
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
