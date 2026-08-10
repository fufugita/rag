// Package embedder wraps the Nomic-embed-text-v1.5 ONNX model in-process.
//
// It loads the model via yalue/onnxruntime_go (CGo against libonnxruntime),
// tokenizes input via a sugarme/tokenizer WordPiece builder wired from the
// Nomic tokenizer.json, applies the asymmetric search_query:/search_document:
// prefix protocol, mean-pools over the attention mask, and L2-normalizes to a
// 768-dim float32 vector.
//
// The reference pipeline (Python) lives at
// workflow/phases/01-mvp-slice-wiki-only-quiet-mode/artifacts/gate/embed.py
// and produced the golden vector the parity test checks.
package embedder

// Asymmetric prefix protocol (embedding-model.md §4 / Nomic model card).
//
// Nomic-embed-text-v1.5 is trained with two special prefix tokens that nudge
// queries and documents into a shared retrieval-friendly space:
//   - "search_query: "    prepended at query time
//   - "search_document: " prepended at index time
//
// The trailing space is part of the prefix.
const (
	// DocPrefix is prepended to text being indexed as a document.
	DocPrefix = "search_document: "
	// QueryPrefix is prepended to text being embedded as a query.
	QueryPrefix = "search_query: "
)

// ApplyDocPrefix prepends the document prefix to text.
func ApplyDocPrefix(text string) string { return DocPrefix + text }

// ApplyQueryPrefix prepends the query prefix to text.
func ApplyQueryPrefix(text string) string { return QueryPrefix + text }

// applyPrefix prepends the given prefix exactly once. It is idempotent: if the
// text already starts with the prefix (or the other prefix), the prefix is not
// added again. This guards against double-prefixing when a caller already
// prefixed and passes through a second applier.
func applyPrefix(prefix, text string) string {
	if startsWithAnyPrefix(text) {
		return text
	}
	return prefix + text
}

// startsWithAnyPrefix reports whether text already begins with either prefix.
func startsWithAnyPrefix(text string) bool {
	return hasPrefix(text, DocPrefix) || hasPrefix(text, QueryPrefix)
}

// hasPrefix is a local strings.HasPrefix so this file has no imports.
func hasPrefix(s, prefix string) bool {
	if len(s) < len(prefix) {
		return false
	}
	return s[:len(prefix)] == prefix
}
