// Package chunker's corpus readers (Phase 3): turn external corpora
// (claude-mem observations, MemPalace drawers) into uniform items that the
// indexer can chunk + embed alongside wiki files.
package chunker

import (
	"bufio"
	"database/sql"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

// CorpusItem is one unit of text to chunk + embed for a corpus.
type CorpusItem struct {
	SourcePath string // synthetic or real path (provenance)
	Text       string // content
	MTime      int64
	Corpus     string // "wiki" | "claude-mem" | "mempalace"
	SHA256     string // content hash (staleness)
}

// KnownCorpora is the set of indexable corpus names.
//
// mempalace is deliberately absent: it was decommissioned (CLAUDE.md: do not
// reference mempalace tools) and its database no longer opens, so listing it
// here made `rag index all` abort on it. readMemPalaceCorpus is kept so a
// revival is a one-line change; add the name back here when its data returns.
var KnownCorpora = []string{"wiki", "wiki-images", "claude-mem", "writeups", "cve", "sessions", "external-cves"}

// ValidCorpus reports whether name is a known corpus.
func ValidCorpus(name string) bool {
	for _, c := range KnownCorpora {
		if c == name {
			return true
		}
	}
	return false
}

// ReadCorpus reads a corpus into uniform items.
//   - "wiki": walk root for .md files (existing behavior).
//   - "claude-mem": observations from ~/.claude-mem/claude-mem.db.
//   - "mempalace": drawers from ~/.mempalace/palace/chroma.sqlite3.
//   - "writeups": PATT corpus from the writeup-search MCP (Phase 6a).
//   - "cve": nuclei-templates CVE index (Phase 6b).
func ReadCorpus(name, wikiRoot string) ([]CorpusItem, error) {
	return ReadCorpusWithExcludes(name, wikiRoot, nil)
}

// ReadCorpusWithExcludes is ReadCorpus with directory-exclusion substrings
// applied to the wiki walk (the --exclude flag; previously parsed but never
// wired through, so external-CVE dump dirs were indexed at full trust).
func ReadCorpusWithExcludes(name, wikiRoot string, exclude []string) ([]CorpusItem, error) {
	switch name {
	case "wiki":
		return readWikiCorpus(wikiRoot, exclude)
	case "wiki-images":
		return readWikiImages(wikiRoot)
	case "claude-mem":
		return readassistantMemCorpus()
	case "mempalace":
		return readMemPalaceCorpus()
	case "writeups":
		return readWriteupsCorpus()
	case "cve":
		return readCVECorpus()
	case "sessions":
		return readSessionsCorpus()
	case "external-cves":
		return readExternalCVEsCorpus(wikiRoot)
	default:
		return nil, fmt.Errorf("unknown corpus %q (known: %v)", name, KnownCorpora)
	}
}

// readWikiCorpus walks a directory for .md files, skipping dirs whose path
// contains any exclude substring.
func readWikiCorpus(root string, exclude []string) ([]CorpusItem, error) {
	if root == "" {
		root = os.Getenv("RAG_WIKI_ROOT")
	}
	// Apply the generated-artifact exclusions even when the caller passes none.
	// `rag index all` passes none, and without this the daily cron (which names
	// these two explicitly) and a manual full reindex produced different
	// indexes from the same vault. graphify-out/GRAPH_REPORT.md is a 1.9MB
	// machine-written inventory of every file in the vault: as chunks it is
	// 7,872 near-empty fragments that swamp k-NN, and it is regenerated, so
	// nothing is lost by leaving it out. external-cves is its own corpus.
	for _, d := range []string{"graphify-out", "external-cves"} {
		found := false
		for _, e := range exclude {
			if e == d {
				found = true
				break
			}
		}
		if !found {
			exclude = append(exclude, d)
		}
	}
	files, err := WalkMarkdownFiles(root, exclude)
	if err != nil {
		return nil, err
	}
	var out []CorpusItem
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		fi, _ := os.Stat(f)
		var mtime int64
		if fi != nil {
			mtime = fi.ModTime().Unix()
		}
		out = append(out, CorpusItem{
			SourcePath: f,
			Text:       string(data),
			MTime:      mtime,
			Corpus:     "wiki",
			SHA256:     sha256Hex(data),
		})
	}
	return out, nil
}

// readExternalCVEsCorpus reads the threat-feed markdown the weekly refresh
// writes into <wiki>/concepts/external-cves (NVD, OSV, CISA KEV, ExploitDB,
// GHSA). It is a corpus of its own rather than part of "wiki" for two reasons:
// 5,767 generated files would make every wiki index pay for them, and they are
// feed data, which should not sit at the operator's own notes' trust level in
// the same ranking.
//
// An empty or absent directory is a normal state before the first refresh
// writes anything, so it yields no items rather than an error — the caller's
// "no items found" message is clearer than a bare lstat failure.
func readExternalCVEsCorpus(wikiRoot string) ([]CorpusItem, error) {
	// Precedence: an explicit directory argument (the caller named one), then
	// RAG_EXTERNAL_CVES_ROOT, then <wiki root>/concepts/external-cves. The
	// argument must win — the refresh script passes the converted dump's path
	// directly, and ignoring it indexed an empty directory.
	root := ""
	if wikiRoot != "" {
		root = wikiRoot
	}
	if root == "" {
		root = os.Getenv("RAG_EXTERNAL_CVES_ROOT")
	}
	if root == "" {
		base := os.Getenv("RAG_WIKI_ROOT")
		if base == "" {
			return nil, fmt.Errorf("external-cves: pass a directory or set RAG_WIKI_ROOT / RAG_EXTERNAL_CVES_ROOT")
		}
		root = filepath.Join(base, "concepts", "external-cves")
	}
	if _, err := os.Stat(root); err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	files, err := WalkMarkdownFiles(root, nil)
	if err != nil {
		return nil, err
	}
	var out []CorpusItem
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		fi, _ := os.Stat(f)
		var mtime int64
		if fi != nil {
			mtime = fi.ModTime().Unix()
		}
		out = append(out, CorpusItem{
			SourcePath: f,
			Text:       string(data),
			MTime:      mtime,
			Corpus:     "external-cves",
			SHA256:     sha256Hex(data),
		})
	}
	return out, nil
}

// imageExts is the set of file extensions we treat as images.
var imageExts = map[string]bool{
	".png": true, ".jpg": true, ".jpeg": true,
	".gif": true, ".svg": true, ".webp": true,
}

// readWikiImages scans markdown files for ![alt](path) references and
// returns one CorpusItem per referenced image. The Text field contains
// the alt text (or filename if empty) plus the source markdown filename
// for context. Synthetic path: wiki-images://<abs-path-to-image>.
func readWikiImages(root string) ([]CorpusItem, error) {
	if root == "" {
		root = os.Getenv("RAG_WIKI_ROOT")
	}
	files, err := WalkMarkdownFiles(root, nil)
	if err != nil {
		return nil, err
	}

	// Regex: ![alt text](path) — captures alt and path.
	imgRefRe := imageRefRegex()

	seen := map[string]bool{} // deduplicate by image path
	var out []CorpusItem

	for _, mdFile := range files {
		data, err := os.ReadFile(mdFile)
		if err != nil {
			continue
		}
		matches := imgRefRe.FindAllSubmatch(data, -1)
		if len(matches) == 0 {
			continue
		}
		mdDir := filepath.Dir(mdFile)

		for _, m := range matches {
			alt := string(m[1])
			imgPath := string(m[2])

			// Resolve relative paths against the markdown file's directory.
			if !filepath.IsAbs(imgPath) {
				imgPath = filepath.Join(mdDir, imgPath)
			}

			// Check extension.
			ext := strings.ToLower(filepath.Ext(imgPath))
			if !imageExts[ext] {
				continue
			}

			// Check file exists.
			if _, err := os.Stat(imgPath); err != nil {
				continue
			}

			// Deduplicate.
			if seen[imgPath] {
				continue
			}
			seen[imgPath] = true

			// Read file hash.
			imgData, err := os.ReadFile(imgPath)
			if err != nil {
				continue
			}
			fi, _ := os.Stat(imgPath)
			var mtime int64
			if fi != nil {
				mtime = fi.ModTime().Unix()
			}

			// Text context: alt text + source markdown filename.
			text := alt
			if text == "" {
				text = filepath.Base(imgPath)
			}
			text += " [source: " + filepath.Base(mdFile) + "]"

			out = append(out, CorpusItem{
				SourcePath: imgPath,
				Text:       text,
				MTime:      mtime,
				Corpus:     "wiki-images",
				SHA256:     sha256Hex(imgData),
			})
		}
	}
	return out, nil
}

// claudeMemDBPath is the canonical claude-mem sqlite DB.
func claudeMemDBPath() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, ".claude-mem", "claude-mem.db")
	}
	return filepath.Join(".claude-mem", "claude-mem.db")
}

// readassistantMemCorpus reads observations as corpus items.
// Synthetic source path: claude-mem://<project>/<id>.
func readassistantMemCorpus() ([]CorpusItem, error) {
	db, err := sql.Open("sqlite", claudeMemDBPath())
	if err != nil {
		return nil, fmt.Errorf("open claude-mem db: %w", err)
	}
	defer db.Close()

	// FIX A (2026-10-13, rev2 after cross-review): modern observations
	// carry content in narrative + facts; only 436 legacy rows populated
	// `text` (0.8%), so the old text-only filter made 99.2% of claude-mem
	// unrecallable. Composition rules (see corpus_test.go fixtures):
	//   - body = narrative if present, else facts, else text (legacy)
	//   - facts are APPENDED to narrative when both present (they are
	//     complementary: narrative is prose, facts is a structured list —
	//     COALESCE-else would mask the other field for 52,900 rows)
	//   - title is a prefix only, never the body source (one legacy row
	//     has a text body with an unrelated title; title-as-body masked it)
	rows, err := db.Query(`
SELECT id, project, COALESCE(title,''),
       COALESCE(narrative,''), COALESCE(facts,''), COALESCE(text,''), created_at
FROM observations
ORDER BY id`)
	if err != nil {
		return nil, fmt.Errorf("query observations: %w", err)
	}
	defer rows.Close()

	var out []CorpusItem
	for rows.Next() {
		var id int
		var project, title, narrative, facts, text, createdAt string
		if err := rows.Scan(&id, &project, &title, &narrative, &facts, &text, &createdAt); err != nil {
			return nil, err
		}
		if project == "" {
			project = "unknown"
		}
		// Compose body: narrative primary; facts appended when both present;
		// text is the legacy fallback only when narrative AND facts are empty.
		var body string
		switch {
		case narrative != "" && facts != "":
			body = narrative + "\n\n" + facts
		case narrative != "":
			body = narrative
		case facts != "":
			body = facts
		default:
			body = text // legacy rows (436 total; 1 with a real body)
		}
		// Title as prefix only — never a body source, and only when it is
		// not already the first line of the body.
		content := body
		if title != "" && !strings.HasPrefix(content, title) {
			content = title + "\n\n" + content
		}
		// Final guard: a row with no body AND no title carries no content.
		if strings.TrimSpace(content) == "" {
			continue
		}
		mtime := parseRFC3339Epoch(createdAt)
		out = append(out, CorpusItem{
			SourcePath: fmt.Sprintf("claude-mem://%s/%d", project, id),
			Text:       content,
			MTime:      mtime,
			Corpus:     "claude-mem",
			SHA256:     sha256Hex([]byte(content)),
		})
	}
	return out, rows.Err()
}

// memPalacePath is the canonical MemPalace palace Chroma DB.
func memPalacePath() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, ".mempalace", "palace", "chroma.sqlite3")
	}
	return filepath.Join(".mempalace", "palace", "chroma.sqlite3")
}

// readMemPalaceCorpus reads palace drawers as corpus items.
// The palace is a Chroma sqlite DB; drawer text lives in
// embedding_fulltext_search (rowid = embedding id), metadata in
// embedding_metadata (wing, room, source_file, type).
func readMemPalaceCorpus() ([]CorpusItem, error) {
	db, err := sql.Open("sqlite", memPalacePath())
	if err != nil {
		return nil, fmt.Errorf("open mempalace palace: %w", err)
	}
	defer db.Close()

	rows, err := db.Query(`
SELECT e.rowid, f.string_value
FROM embedding_fulltext_search f
JOIN embeddings e ON e.id = f.rowid
WHERE f.string_value IS NOT NULL AND LENGTH(f.string_value) > 0
ORDER BY e.rowid`)
	if err != nil {
		return nil, fmt.Errorf("query mempalace drawers: %w", err)
	}
	defer rows.Close()

	var out []CorpusItem
	for rows.Next() {
		var id int64
		var text string
		if err := rows.Scan(&id, &text); err != nil {
			return nil, err
		}
		// Pull metadata (wing/room/source_file) for this drawer.
		wing, room, src, mtime := memPalaceMeta(db, id)
		path := fmt.Sprintf("mempalace://%s/%s/%d", wing, room, id)
		if src != "" {
			path = "mempalace://" + src
		}
		out = append(out, CorpusItem{
			SourcePath: path,
			Text:       text,
			MTime:      mtime,
			Corpus:     "mempalace",
			SHA256:     sha256Hex([]byte(text)),
		})
	}
	return out, rows.Err()
}

// memPalaceMeta fetches wing/room/source_file/source_mtime for a drawer id.
func memPalaceMeta(db *sql.DB, id int64) (wing, room, src string, mtime int64) {
	rows, err := db.Query(`SELECT key, string_value, float_value FROM embedding_metadata WHERE id = ?`, id)
	if err != nil {
		return "", "", "", 0
	}
	defer rows.Close()
	for rows.Next() {
		var key, sv string
		var fv sql.NullFloat64
		if err := rows.Scan(&key, &sv, &fv); err != nil {
			continue
		}
		switch key {
		case "wing":
			wing = sv
		case "room":
			room = sv
		case "source_file":
			src = sv
		case "source_mtime":
			if fv.Valid {
				mtime = int64(fv.Float64)
			}
		}
	}
	return wing, room, src, mtime
}

// parseRFC3339Epoch converts an RFC3339 timestamp to epoch seconds (best-effort).
func parseRFC3339Epoch(ts string) int64 {
	if ts == "" {
		return 0
	}
	// RFC3339 with milliseconds, e.g. 2026-06-26T05:00:30.156Z
	for _, layout := range []string{time.RFC3339, "2006-01-02T15:04:05.000Z", "2006-01-02T15:04:05Z"} {
		if t, err := time.Parse(layout, ts); err == nil {
			return t.Unix()
		}
	}
	return 0
}

// writeupsCorpusPath is the PATT corpus root (writeup-search MCP).
func writeupsCorpusPath() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, "venvs", "writeup-search", "src", "corpus")
	}
	return filepath.Join("venvs", "writeup-search", "src", "corpus")
}

// readWriteupsCorpus reads the PATT corpus (techniques/ + payloads/ + any
// writeups/) as corpus items (Phase 6a). Synthetic paths: writeups://<rel>.
func readWriteupsCorpus() ([]CorpusItem, error) {
	root := writeupsCorpusPath()
	files, err := WalkMarkdownFiles(root, nil)
	if err != nil {
		return nil, fmt.Errorf("walk writeups corpus %s: %w", root, err)
	}
	var out []CorpusItem
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		fi, _ := os.Stat(f)
		var mtime int64
		if fi != nil {
			mtime = fi.ModTime().Unix()
		}
		rel, err := filepath.Rel(root, f)
		if err != nil {
			rel = f
		}
		out = append(out, CorpusItem{
			SourcePath: "writeups://" + filepath.ToSlash(rel),
			Text:       string(data),
			MTime:      mtime,
			Corpus:     "writeups",
			SHA256:     sha256Hex(data),
		})
	}
	return out, nil
}

// nucleiCVEsPath is the nuclei-templates CVE index (one JSON object per line).
func nucleiCVEsPath() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, "nuclei-templates", "cves.json")
	}
	return filepath.Join("nuclei-templates", "cves.json")
}

// cveEntry is one line of nuclei's cves.json.
type cveEntry struct {
	ID   string `json:"ID"`
	Info struct {
		Name           string `json:"Name"`
		Severity       string `json:"Severity"`
		Description    string `json:"Description"`
		Classification struct {
			CVSSScore string `json:"CVSSScore"`
		} `json:"Classification"`
	} `json:"Info"`
	FilePath string `json:"file_path"`
}

// readCVECorpus reads the nuclei CVE index as corpus items (Phase 6b).
// One item per CVE: synthetic path cve://<CVE-ID>, text = name + description
// (so semantic CVE search works via rag query --corpus cve).
func readCVECorpus() ([]CorpusItem, error) {
	f, err := os.Open(nucleiCVEsPath())
	if err != nil {
		return nil, fmt.Errorf("open nuclei cves.json: %w", err)
	}
	defer f.Close()
	sc := newScanner(f)
	var out []CorpusItem
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var e cveEntry
		if err := json.Unmarshal(line, &e); err != nil {
			continue
		}
		if e.ID == "" {
			continue
		}
		text := e.Info.Name
		if e.Info.Description != "" {
			text += "\n\n" + e.Info.Description
		}
		out = append(out, CorpusItem{
			SourcePath: "cve://" + e.ID,
			Text:       text,
			MTime:      0,
			Corpus:     "cve",
			SHA256:     sha256Hex([]byte(text)),
		})
	}
	return out, sc.Err()
}

// newScanner is a tiny alias to keep imports tidy.
func newScanner(r interface{ Read([]byte) (int, error) }) *bufio.Scanner {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1024*1024), 1024*1024) // cves descriptions can be long
	return sc
}

// corpusJSON is used to marshal/unmarshal corpus definitions if needed.
type corpusJSON struct {
	Name  string `json:"name"`
	Path  string `json:"path,omitempty"`
	Extra string `json:"extra,omitempty"`
}

var _ = json.Marshal

// imageRefRegex returns a compiled regex for markdown image references:
// ![alt text](path). Group 1 = alt text, Group 2 = path.
func imageRefRegex() *regexp.Regexp {
	return regexp.MustCompile(`!\[([^\]]*)\]\(([^)]+)\)`)
}

// readSessionsCorpus reads session transcripts converted to markdown by
// scripts/sessions-to-md.py. This replaces claude-mem's broken observation
// distillation — the raw session JSONL transcripts are converted to markdown
// and indexed directly. Source: ~/.local/share/rag/sessions/.
func readSessionsCorpus() ([]CorpusItem, error) {
	var root string
	if d, err := os.UserHomeDir(); err == nil {
		root = filepath.Join(d, ".local", "share", "rag", "sessions")
	} else {
		root = filepath.Join(".local", "share", "rag", "sessions")
	}
	files, err := WalkMarkdownFiles(root, nil)
	if err != nil {
		return nil, fmt.Errorf("walk sessions dir %s: %w", root, err)
	}
	var out []CorpusItem
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		fi, _ := os.Stat(f)
		var mtime int64
		if fi != nil {
			mtime = fi.ModTime().Unix()
		}
		out = append(out, CorpusItem{
			SourcePath: f,
			Text:       string(data),
			MTime:      mtime,
			Corpus:     "sessions",
			SHA256:     sha256Hex(data),
		})
	}
	return out, nil
}
