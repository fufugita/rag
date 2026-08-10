package embedder

import (
	"testing"
)

func TestApplyDocPrefix(t *testing.T) {
	got := ApplyDocPrefix("test")
	want := "search_document: test"
	if got != want {
		t.Errorf("ApplyDocPrefix(%q) = %q, want %q", "test", got, want)
	}
}

func TestApplyQueryPrefix(t *testing.T) {
	got := ApplyQueryPrefix("test")
	want := "search_query: test"
	if got != want {
		t.Errorf("ApplyQueryPrefix(%q) = %q, want %q", "test", got, want)
	}
}

func TestPrefixEmpty(t *testing.T) {
	if got := ApplyDocPrefix(""); got != DocPrefix {
		t.Errorf("ApplyDocPrefix(empty) = %q, want %q", got, DocPrefix)
	}
	if got := ApplyQueryPrefix(""); got != QueryPrefix {
		t.Errorf("ApplyQueryPrefix(empty) = %q, want %q", got, QueryPrefix)
	}
}

func TestPrefixIdempotent(t *testing.T) {
	// Applying a prefix to already-prefixed text must not double-prefix.
	cases := []struct {
		prefix string
		text   string
	}{
		{DocPrefix, "doc text"},
		{QueryPrefix, "query text"},
	}
	for _, tc := range cases {
		once := applyPrefix(tc.prefix, tc.text)
		twice := applyPrefix(tc.prefix, once)
		if once != twice {
			t.Errorf("applyPrefix not idempotent: once=%q twice=%q", once, twice)
		}
		if got := applyPrefix(QueryPrefix, ApplyDocPrefix("x")); got != ApplyDocPrefix("x") {
			t.Errorf("re-prefixing a doc-prefixed text changed it: %q", got)
		}
	}
}

func TestStartsWithAnyPrefix(t *testing.T) {
	cases := []struct {
		in   string
		want bool
	}{
		{"search_document: x", true},
		{"search_query: x", true},
		{"plain text", false},
		{"search_document:", false}, // missing trailing space+content
		{"", false},
		{" search_document: x", false}, // leading space breaks it
	}
	for _, tc := range cases {
		if got := startsWithAnyPrefix(tc.in); got != tc.want {
			t.Errorf("startsWithAnyPrefix(%q) = %v, want %v", tc.in, got, tc.want)
		}
	}
}
