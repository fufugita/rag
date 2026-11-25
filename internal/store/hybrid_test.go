package store

import (
	"strings"
	"testing"
)

// mkHit builds a Hit for fusion tests without touching the DB.
func mkHit(id string) Hit { return Hit{Chunk: Chunk{ID: id}} }

func ids(hits []Hit) []string {
	out := make([]string, len(hits))
	for i, h := range hits {
		out[i] = h.Chunk.ID
	}
	return out
}

// A document ranked #1 by both sides must come first, and one present in
// both lists must beat one present in only one — that is the point of RRF.
func TestFuseRRF_AgreementWins(t *testing.T) {
	lexical := []Hit{mkHit("both"), mkHit("lexonly")}
	vector := []Hit{mkHit("both"), mkHit("veconly")}

	got := fuseRRF(lexical, vector)
	if got[0].Chunk.ID != "both" {
		t.Fatalf("agreement should win, got %v", ids(got))
	}
	// both = 1/61 + 1/61 ; lexonly = 1/62 ; veconly = 1/62
	if got[0].Score <= got[1].Score {
		t.Fatalf("fused score for the shared hit must exceed a single-list hit: %v", got)
	}
}

// Missing from both lists = missing from the result. No padding, no zeros.
func TestFuseRRF_EmptyLists(t *testing.T) {
	if got := fuseRRF(nil, nil); len(got) != 0 {
		t.Fatalf("expected no hits, got %v", ids(got))
	}
}

// Determinism is a contract of this store (see Search's doc comment). Equal
// fused scores must break on chunk ID, not on map iteration order, or the
// evaluator's replay receipts stop matching.
func TestFuseRRF_DeterministicTieBreak(t *testing.T) {
	a := fuseRRF([]Hit{mkHit("b")}, []Hit{mkHit("a")})
	for i := 0; i < 20; i++ {
		b := fuseRRF([]Hit{mkHit("b")}, []Hit{mkHit("a")})
		if strings.Join(ids(a), ",") != strings.Join(ids(b), ",") {
			t.Fatalf("unstable ordering: %v vs %v", ids(a), ids(b))
		}
	}
	// "a" and "b" are both rank 1 in exactly one list -> equal score -> ID asc.
	if got := ids(a); got[0] != "a" || got[1] != "b" {
		t.Fatalf("tie should break on ID, got %v", got)
	}
}

// A hit seen lexically should pick up the vector from the other list, so a
// caller reading Hit.Chunk.Vector after a hybrid query is not surprised.
func TestFuseRRF_CarriesVector(t *testing.T) {
	lex := []Hit{{Chunk: Chunk{ID: "x"}}}
	vec := []Hit{{Chunk: Chunk{ID: "x", Vector: []float32{1, 2}}}}
	got := fuseRRF(lex, vec)
	if len(got) != 1 || len(got[0].Chunk.Vector) != 2 {
		t.Fatalf("vector should be carried from the vector list: %+v", got)
	}
}

// User text must never reach FTS5 as syntax. A bare quote in an unquoted
// expression is a parse error; a `-` or `*` changes meaning.
func TestToMatchExpr_QuotesAndDropsNoise(t *testing.T) {
	cases := map[string]string{
		"JWT alg none key confusion": `"JWT" AND "alg" AND "none" AND "key" AND "confusion"`,
		"IntentClaimTTL":             `"IntentClaimTTL"`,
		`he said "hi"`:               `"he" AND "said" AND "hi"`,
		"a b c":                      "",                      // all shorter than 2 runes
		"   ":                        "",                      // whitespace
		"GHSA-fq7j-8hxj-jfqh":        `"GHSA-fq7j-8hxj-jfqh"`, // identifiers survive intact
		"NEAR(foo bar)":              `"NEAR" AND "foo" AND "bar"`,
	}
	for in, want := range cases {
		if got := toMatchExpr(in); got != want {
			t.Errorf("toMatchExpr(%q) = %q, want %q", in, got, want)
		}
	}
}

// A pathological query must not build an unbounded MATCH expression.
func TestToMatchExpr_BoundsTerms(t *testing.T) {
	long := strings.Repeat("word ", 100)
	if n := strings.Count(toMatchExpr(long), "AND"); n > 15 {
		t.Fatalf("expression should be bounded to 16 terms, got %d ANDs", n)
	}
}
func TestLooksLikeIdentifier(t *testing.T) {
	yes := []string{"IntentClaimTTL", "GHSA-fq7j-8hxj-jfqh", "model_fp16.onnx", "v0.1.0", "rag-query", "port 8080"}
	no := []string{"how does nmap detect service versions", "memory layers and session memory stack",
		"pentest report writing structure", "sliver C2 setup playbook", "canary rules of engagement"}
	for _, q := range yes {
		if !looksLikeIdentifier(q) {
			t.Errorf("expected identifier-shaped: %q", q)
		}
	}
	for _, q := range no {
		if looksLikeIdentifier(q) {
			t.Errorf("expected prose: %q", q)
		}
	}
}
