// Package chunker splits markdown files into deterministic, structure-aware
// chunks for embedding and retrieval (chunking.md §4).
//
// Design (chunking.md):
//   - Goldmark AST with a wikilink extension for [[target]]/![[embed]] nodes.
//   - YAML frontmatter extracted as metadata, never embedded in chunk text.
//   - Section boundaries at H2/H3; content before the first heading is the
//     "preamble" chunk; H1 is document-level (no boundary).
//   - Target chunk ~500 tokens (~2000 chars), hard cap 800 tokens (~3200 chars).
//   - Fenced code blocks are atomic: never split mid-block; oversized blocks
//     emit as their own chunk with oversized=true + code_lang.
//   - Wikilinks preserved in text, extracted to linked_pages metadata;
//     ![[embeds]] replaced with "[embedded: target]".
//   - Chunk ID = sha256(source + ":" + section + ":" + chunk_index)[:16]
//     (deterministic, stable across re-indexes).
package chunker

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/yuin/goldmark"
	"github.com/yuin/goldmark/ast"
	"github.com/yuin/goldmark/extension"
	"github.com/yuin/goldmark/parser"
	"github.com/yuin/goldmark/text"
	"go.abhg.dev/goldmark/wikilink"
	"gopkg.in/yaml.v3"
)

// Options configures chunking behavior.
type Options struct {
	// TargetTokens is the approximate chunk size in tokens (default 500).
	TargetTokens int
	// MaxTokens is the hard cap in tokens (default 800).
	MaxTokens int
	// MinTokens is the minimum chunk size in tokens (default 100).
	MinTokens int
	// MaxBytes is the hard cap in bytes (≈ 4 × MaxTokens, English avg).
	MaxBytes int
}

// DefaultOptions returns the production defaults.
func DefaultOptions() Options {
	return Options{
		TargetTokens: 500,
		MaxTokens:    800,
		MinTokens:    100,
		MaxBytes:     3200,
	}
}

// Chunk is one output unit of the chunker (schema per chunking.md §5).
type Chunk struct {
	ID          string         `json:"id"`
	FileHash    string         `json:"file_hash"`
	Text        string         `json:"text"`
	Source      string         `json:"source"`
	Section     string         `json:"section"`
	LineStart   int            `json:"line_start"`
	LineEnd     int            `json:"line_end"`
	Frontmatter map[string]any `json:"frontmatter,omitempty"`
	LinkedPages []string       `json:"linked_pages,omitempty"`
	CodeBlock   bool           `json:"code_block"`
	CodeLang    string         `json:"code_lang,omitempty"`
	Oversized   bool           `json:"oversized"`
	ChunkIndex  int            `json:"chunk_index"`
	ChunkTotal  int            `json:"chunk_total"`
}

// frontmatterDelimiter matches a line that is exactly three dashes (with optional
// trailing spaces) — the standard YAML frontmatter fence.
var frontmatterDelimiter = regexp.MustCompile(`^---[ \t]*$`)

// Chunker splits markdown into chunks.
type Chunker struct {
	opts Options
	md   goldmark.Markdown
}

// New creates a Chunker with the given options (DefaultOptions if zero).
func New(opts Options) *Chunker {
	if opts.TargetTokens == 0 {
		opts = DefaultOptions()
	}
	md := goldmark.New(
		goldmark.WithExtensions(
			extension.GFM,
			&wikilink.Extender{},
		),
	)
	return &Chunker{opts: opts, md: md}
}

// ChunkFile reads path and chunks it. Returns an error for unreadable files.
func (c *Chunker) ChunkFile(path string) ([]Chunk, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	fileHash := sha256Hex(data)
	chunks, err := c.ChunkContent(data, path)
	if err != nil {
		return nil, err
	}
	for i := range chunks {
		chunks[i].FileHash = fileHash
		chunks[i].ChunkIndex = i
		chunks[i].ChunkTotal = len(chunks)
	}
	return chunks, nil
}

// ChunkContent chunks raw markdown. sourcePath is used for provenance and ID
// generation. ChunkIndex/ChunkTotal are left 0 here (set by ChunkFile).
func (c *Chunker) ChunkContent(content []byte, sourcePath string) ([]Chunk, error) {
	// 1. Strip + parse frontmatter.
	body, fm, err := parseFrontmatter(content)
	if err != nil {
		return nil, fmt.Errorf("%s: frontmatter: %w", sourcePath, err)
	}

	// 2. Parse the body into an AST.
	reader := text.NewReader(body)
	doc := c.md.Parser().Parse(reader, parser.WithContext(parser.NewContext()))

	// 3. Walk the AST top-down, grouping content into sections by heading level.
	var sections []section
	collectSections(doc, body, &sections)

	// 4. Split each section into chunks (respecting size budget + code blocks).
	var chunks []Chunk
	for _, sec := range sections {
		secChunks := c.splitSection(body[sec.start:sec.end], sec.heading, sourcePath, body)
		chunks = append(chunks, secChunks...)
	}

	// 6. Assign chunk indexes, totals, and IDs.
	total := len(chunks)
	for i := range chunks {
		chunks[i].ChunkIndex = i
		chunks[i].ChunkTotal = total
		chunks[i].ID = chunkID(sourcePath, chunks[i].Section, i)
		chunks[i].Frontmatter = fm
	}
	return chunks, nil
}

// collectSections walks the AST, recording contiguous byte ranges under each
// heading. H1 does not create a boundary; the opening content before the first
// H2 is the preamble section.
func collectSections(doc ast.Node, src []byte, out *[]section) {
	var cur *section // nil = haven't started a section yet
	flush := func(end int) {
		if cur != nil {
			cur.end = end
			if cur.end > cur.start {
				*out = append(*out, *cur)
			}
			cur = nil
		}
	}
	// Seed a preamble section for content before the first H2.
	cur = &section{heading: "", start: 0}

	ast.Walk(doc, func(n ast.Node, entering bool) (ast.WalkStatus, error) {
		if !entering {
			return ast.WalkContinue, nil
		}
		switch h := n.(type) {
		case *ast.Heading:
			if h.Level == 2 || h.Level == 3 {
				// An ATX heading with no text ("## " on its own line) parses
				// with zero line segments, and Segments.At(0) panics on an
				// empty set. One such heading anywhere in the corpus killed the
				// whole run (reproduced 2026-11-26 against the sessions corpus,
				// which aborted on the first file it reached). A heading with no
				// lines has no byte offset to section at, so skip it and let
				// the text fall under the current section.
				if h.Lines().Len() == 0 {
					return ast.WalkContinue, nil
				}
				// End current section at the heading's byte offset.
				flush(h.Lines().At(0).Start)
				// Start a new section named by this heading's text.
				title := renderInline(h, src)
				lvl := "H2"
				if h.Level == 3 {
					lvl = "H3"
				}
				cur = &section{heading: lvl + ": " + title, start: h.Lines().At(0).Start}
				return ast.WalkSkipChildren, nil
			}
		case *ast.FencedCodeBlock:
			// Fenced code is handled during text extraction; no heading logic here.
			// But we must ensure it belongs to the current section (it does — it's
			// walked within the section's range).
		}
		return ast.WalkContinue, nil
	})
	flush(len(src))
}

// splitSection splits one section's text into size-budgeted chunks, keeping
// code blocks atomic.
func (c *Chunker) splitSection(sec []byte, heading, source string, body []byte) []Chunk {
	// First try the whole section as one chunk if it fits.
	if estTokens(sec) <= c.opts.MaxTokens {
		return []Chunk{makeChunk(sec, heading, source, body, false, "")}
	}

	// The section is too big: split into sub-chunks at paragraph boundaries,
	// keeping code blocks atomic.
	var chunks []Chunk
	var cur bytes.Buffer
	flush := func() {
		if cur.Len() == 0 {
			return
		}
		chunks = append(chunks, makeChunk(cur.Bytes(), heading, source, body, false, ""))
		cur.Reset()
	}

	// Walk the section content: identify code block spans vs text.
	// We parse the section again as its own document to find code blocks.
	secReader := text.NewReader(sec)
	secDoc := c.md.Parser().Parse(secReader)
	codeSpans := findCodeBlockSpans(secDoc, sec)

	pos := 0
	for _, span := range codeSpans {
		// Text between pos and span.start goes through paragraph splitting.
		if span.start > pos {
			splitParagraphs(sec[pos:span.start], &cur, &chunks, c.opts, heading, source, body)
		}
		// The code block itself: atomic.
		codeText := sec[span.start:span.end]
		lang := span.lang
		if estTokens(codeText) > c.opts.MaxTokens {
			chunks = append(chunks, makeChunk(codeText, heading, source, body, true, lang))
		} else if cur.Len() > 0 && estTokens(cur.Bytes())+estTokens(codeText) <= c.opts.MaxTokens {
			// Join with preceding paragraph if both fit.
			cur.Write(codeText)
		} else {
			flush()
			chunks = append(chunks, makeChunk(codeText, heading, source, body, true, lang))
		}
		pos = span.end
	}
	if pos < len(sec) {
		splitParagraphs(sec[pos:], &cur, &chunks, c.opts, heading, source, body)
	}
	flush()
	if len(chunks) == 0 {
		// Fallback: whole section as one chunk even if oversized.
		chunks = append(chunks, makeChunk(sec, heading, source, body, false, ""))
	}
	return chunks
}

// splitParagraphs splits text at blank lines, joining paragraphs into cur until
// the size cap, then flushing.
func splitParagraphs(text []byte, cur *bytes.Buffer, chunks *[]Chunk, opts Options, heading, source string, body []byte) {
	paragraphs := bytes.Split(text, []byte("\n\n"))
	for _, p := range paragraphs {
		if len(bytes.TrimSpace(p)) == 0 {
			continue
		}
		if cur.Len() > 0 && estTokens(cur.Bytes())+estTokens(p) <= opts.MaxTokens {
			if cur.Len() > 0 {
				cur.Write([]byte("\n\n"))
			}
			cur.Write(p)
		} else {
			if cur.Len() > 0 {
				*chunks = append(*chunks, makeChunk(cur.Bytes(), heading, source, body, false, ""))
				cur.Reset()
			}
			// If a single paragraph exceeds the cap, hard-split it at sentences.
			if estTokens(p) > opts.MaxTokens {
				for _, piece := range splitLongParagraph(p, opts.MaxBytes) {
					*chunks = append(*chunks, makeChunk(piece, heading, source, body, false, ""))
				}
			} else {
				cur.Write(p)
			}
		}
	}
}

// splitLongParagraph splits a single oversized paragraph at sentence boundaries
// (". "), never mid-word, keeping pieces ≤ maxBytes.
func splitLongParagraph(p []byte, maxBytes int) [][]byte {
	// Split into sentences.
	sentences := regexp.MustCompile(`(?m)([^.!?]*[.!?]+[ \t]*)`).FindAll(p, -1)
	if len(sentences) <= 1 {
		// No clean sentence split: hard-chop at maxBytes.
		var out [][]byte
		for len(p) > maxBytes {
			cut := bytes.LastIndexByte(p[:maxBytes+1], ' ')
			if cut <= 0 {
				cut = maxBytes
			}
			out = append(out, p[:cut])
			p = p[cut:]
		}
		if len(p) > 0 {
			out = append(out, p)
		}
		return out
	}
	var out [][]byte
	var cur []byte
	for _, s := range sentences {
		// A single "sentence" can itself exceed the cap — a generated report,
		// a minified blob, or prose with no full stop for kilobytes. Appending
		// it whole produced one enormous chunk that the embedder then failed
		// on (`broadcast an axis by a dimension other than 1. 3504 by 3505`,
		// 2026-11-25, which aborted a full reindex). Chop it at maxBytes first;
		// this is the same rule the no-sentence fallback above already used.
		if len(s) > maxBytes {
			if len(cur) > 0 {
				out = append(out, cur)
				cur = nil
			}
			for len(s) > maxBytes {
				cut := bytes.LastIndexByte(s[:maxBytes+1], ' ')
				if cut <= 0 {
					cut = maxBytes
				}
				out = append(out, s[:cut])
				s = s[cut:]
			}
			if len(s) > 0 {
				out = append(out, s)
			}
			continue
		}
		if len(cur)+len(s) > maxBytes && len(cur) > 0 {
			out = append(out, cur)
			cur = nil
		}
		cur = append(cur, s...)
	}
	if len(cur) > 0 {
		out = append(out, cur)
	}
	return out
}

// makeChunk renders a byte range into a Chunk, computing linked_pages textually.
func makeChunk(sec []byte, heading, source string, body []byte, isCode bool, lang string) Chunk {
	// Normalize embeds to placeholders BEFORE rendering (rendering strips them).
	text := strings.TrimSpace(renderMarkdownText(normalizeEmbedsBytes(sec)))

	// Compute line range in the ORIGINAL file for provenance. We can't map
	// offsets precisely without re-parsing; compute from the raw content.
	lineStart, lineEnd := offsetToLines(body, sec)

	linked := linkedPagesFor(sec)

	c := Chunk{
		Text:        text,
		Source:      source,
		Section:     heading,
		LineStart:   lineStart,
		LineEnd:     lineEnd,
		LinkedPages: linked,
		CodeBlock:   isCode,
		CodeLang:    lang,
	}
	if estTokens([]byte(text)) > 800 {
		c.Oversized = true
	}
	return c
}

// renderMarkdownText renders markdown to plain-ish text by extracting text from
// the AST without markup. Uses a lightweight approach: re-parse the fragment and
// walk text nodes.
func renderMarkdownText(fragment []byte) string {
	// We render at chunking time without the full AST (chunks may be assembled
	// from sub-pieces). Use goldmark to convert to plain text-ish output.
	md := goldmark.New(goldmark.WithExtensions(extension.GFM, &wikilink.Extender{}))
	var buf bytes.Buffer
	if err := md.Convert(fragment, &buf); err != nil {
		return string(fragment)
	}
	// Goldmark's HTML output: strip tags to approximate plain text.
	return stripHTML(buf.String())
}

// stripHTML removes HTML tags and decodes common entities, approximating the
// plain text of a markdown fragment.
func stripHTML(s string) string {
	s = regexp.MustCompile(`<[^>]+>`).ReplaceAllString(s, "")
	s = strings.ReplaceAll(s, "&amp;", "&")
	s = strings.ReplaceAll(s, "&lt;", "<")
	s = strings.ReplaceAll(s, "&gt;", ">")
	s = strings.ReplaceAll(s, "&#34;", `"`)
	s = strings.ReplaceAll(s, "&quot;", `"`)
	s = strings.ReplaceAll(s, "&#39;", "'")
	s = strings.ReplaceAll(s, "&nbsp;", " ")
	s = strings.ReplaceAll(s, "&#x27;", "'")
	s = strings.ReplaceAll(s, "&lt;", "<")
	return strings.TrimSpace(s)
}

// normalizeEmbedsBytes replaces ![[embed]] with a placeholder in raw bytes,
// before markdown rendering (so the placeholder survives render-to-text).
func normalizeEmbedsBytes(b []byte) []byte {
	re := regexp.MustCompile(`!\[\[([^\]|]+)(\|[^\]]*)?\]\]`)
	return re.ReplaceAll(b, []byte("[embedded: $1]"))
}

// estTokens estimates token count as len(text)/4 (English average, chunking.md §8).
func estTokens(b []byte) int {
	return len(b) / 4
}

// parseFrontmatter splits YAML frontmatter (between --- fences) from the body.
// Returns the body (content after frontmatter) and the parsed metadata map.
func parseFrontmatter(content []byte) (body []byte, fm map[string]any, err error) {
	lines := bytes.Split(content, []byte("\n"))
	if len(lines) < 2 || !frontmatterDelimiter.Match(lines[0]) {
		return content, nil, nil
	}
	end := -1
	for i := 1; i < len(lines); i++ {
		if frontmatterDelimiter.Match(lines[i]) {
			end = i
			break
		}
	}
	if end < 0 {
		return content, nil, nil // opening fence but no closing; treat as body
	}
	fmBytes := bytes.Join(lines[1:end], []byte("\n"))
	if len(bytes.TrimSpace(fmBytes)) == 0 {
		// Empty frontmatter: no metadata.
		return bytes.Join(lines[end+1:], []byte("\n")), nil, nil
	}
	fm = map[string]any{}
	if err := yaml.Unmarshal(fmBytes, &fm); err != nil {
		// Malformed frontmatter: keep body but no metadata (fail-graceful).
		return bytes.Join(lines[end+1:], []byte("\n")), nil, nil
	}
	// Join remaining lines (after closing fence) as the body.
	return bytes.Join(lines[end+1:], []byte("\n")), fm, nil
}

// chunkID computes sha256(source:section:index)[:16].
func chunkID(source, section string, index int) string {
	return sha256Hex([]byte(fmt.Sprintf("%s:%s:%d", source, section, index)))[:16]
}

// sha256Hex returns the lowercase hex SHA-256 of b.
func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// offsetToLines maps a byte range to 1-based line numbers in the source.
func offsetToLines(src, frag []byte) (int, int) {
	startIdx := bytes.Index(src, frag)
	if startIdx < 0 {
		return 0, 0
	}
	lineStart := 1 + bytes.Count(src[:startIdx], []byte("\n"))
	lineEnd := lineStart + bytes.Count(frag, []byte("\n"))
	return lineStart, lineEnd
}

// section is a contiguous byte range under a heading (or the preamble).
type section struct {
	heading string // "H2: Title" path, "" for preamble
	start   int    // byte offset (into body)
	end     int
}

// wikilinkRe matches [[target]], [[target|label]], and ![[embed]] forms.
var wikilinkRe = regexp.MustCompile(`!?\[\[([^\[\]|]+)(?:\|[^\]]*)?\]\]`)

// linkedPagesFor returns the unique wikilink targets appearing in fragment.
func linkedPagesFor(frag []byte) []string {
	var out []string
	seen := map[string]bool{}
	for _, m := range wikilinkRe.FindAllSubmatch(frag, -1) {
		if len(m) < 2 {
			continue
		}
		target := strings.TrimSpace(string(m[1]))
		// Skip fragment-only links like [[#Foo]].
		if target == "" || strings.HasPrefix(target, "#") {
			continue
		}
		if !seen[target] {
			seen[target] = true
			out = append(out, target)
		}
	}
	sort.Strings(out)
	return out
}

// codeSpan describes a fenced code block's byte range + language.
type codeSpan struct {
	start, end int
	lang       string
}

// findCodeBlockSpans finds fenced code blocks within a parsed document.
func findCodeBlockSpans(doc ast.Node, src []byte) []codeSpan {
	var spans []codeSpan
	ast.Walk(doc, func(n ast.Node, entering bool) (ast.WalkStatus, error) {
		if !entering {
			return ast.WalkContinue, nil
		}
		if fcb, ok := n.(*ast.FencedCodeBlock); ok {
			if segs := fcb.Lines(); segs.Len() > 0 {
				start := segs.At(0).Start
				last := segs.At(segs.Len() - 1)
				end := last.Start + last.Stop - last.Start
				lang := string(fcb.Language(src))
				spans = append(spans, codeSpan{start: start, end: end, lang: lang})
			}
		}
		return ast.WalkContinue, nil
	})
	return spans
}

// renderInline renders a heading node's inline text without markup.
func renderInline(n ast.Node, src []byte) string {
	var buf bytes.Buffer
	ast.Walk(n, func(c ast.Node, entering bool) (ast.WalkStatus, error) {
		if !entering {
			return ast.WalkContinue, nil
		}
		switch t := c.(type) {
		case *ast.Text:
			seg := t.Segment
			buf.Write(src[seg.Start:seg.Stop])
		case *ast.String:
			buf.Write(t.Value)
		}
		return ast.WalkContinue, nil
	})
	return strings.TrimSpace(buf.String())
}

// MarshalFrontmatter serializes frontmatter for storage.
func MarshalFrontmatter(fm map[string]any) (string, error) {
	if len(fm) == 0 {
		return "", nil
	}
	b, err := json.Marshal(fm)
	return string(b), err
}

// UnmarshalFrontmatter deserializes stored frontmatter.
func UnmarshalFrontmatter(s string) (map[string]any, error) {
	if s == "" {
		return nil, nil
	}
	var fm map[string]any
	err := json.Unmarshal([]byte(s), &fm)
	return fm, err
}

// WalkMarkdownFiles returns all .md files under root, skipping hidden dirs and
// any dirs in excludePatterns (simple substring match on path).
func WalkMarkdownFiles(root string, excludePatterns []string) ([]string, error) {
	var out []string
	err := filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if info.IsDir() {
			if path != root && strings.HasPrefix(filepath.Base(path), ".") {
				return filepath.SkipDir // skip hidden dirs (D-03)
			}
			for _, p := range excludePatterns {
				if strings.Contains(path, p) {
					return filepath.SkipDir
				}
			}
			return nil
		}
		if !strings.HasSuffix(info.Name(), ".md") {
			return nil
		}
		out = append(out, path)
		return nil
	})
	sort.Strings(out)
	return out, err
}
