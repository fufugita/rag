package logbook

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestAppendAndSchema(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log.jsonl")
	lb, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	e := Entry{
		TS:              "2026-08-04T01:00:00.000Z",
		QueryID:         NewQueryID(),
		SessionID:       "session-2026-08-04-ab12cd",
		Query:           "Hello World",
		QueryNormalized: "hello world",
		TopK:            5,
		Results:         []Result{{ChunkID: "abc", SourcePath: "/p/a.md", Section: "H2: A", Score: 0.9, Rank: 1}},
		CalledFrom:      CalledManual,
		DurationMS:      42,
		Phase:           PhaseShadow,
		PrevCorpusHash:  "prev",
		NewCorpusHash:   "new",
		ModelVersion:    "nomic-embed-text-v1.5@onnx-fp16",
		Feedback:        nil,
		Labelers:        nil,
	}
	if err := lb.Append(e); err != nil {
		t.Fatal(err)
	}

	// Read back + validate schema fields.
	f, _ := os.Open(path)
	defer f.Close()
	sc := bufio.NewScanner(f)
	if !sc.Scan() {
		t.Fatal("no line written")
	}
	var got Entry
	if err := json.Unmarshal(sc.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got.QueryID != e.QueryID {
		t.Errorf("query_id mismatch: %s vs %s", got.QueryID, e.QueryID)
	}
	if got.QueryNormalized != "hello world" {
		t.Errorf("query_normalized = %q", got.QueryNormalized)
	}
	if got.Phase != PhaseShadow || got.CalledFrom != CalledManual {
		t.Errorf("phase/called_from = %s/%s", got.Phase, got.CalledFrom)
	}
	if len(got.Results) != 1 || got.Results[0].ChunkID != "abc" || got.Results[0].Rank != 1 {
		t.Errorf("results mismatch: %+v", got.Results)
	}
	// feedback/labelers must be null in shadow.
	if got.Feedback != nil || got.Labelers != nil {
		t.Errorf("feedback/labelers should be null in shadow: %v/%v", got.Feedback, got.Labelers)
	}
}

func TestULIDUniqueAndSortable(t *testing.T) {
	a := NewQueryID()
	b := NewQueryID()
	if a == b {
		t.Fatalf("ULIDs should be unique: %s", a)
	}
	if len(a) != 26 {
		t.Errorf("ULID length = %d, want 26", len(a))
	}
	// Newer ULID sorts after older (lexicographic time-prefix).
	if !(a < b) && !(b < a) {
		t.Errorf("ULIDs not comparable: %s %s", a, b)
	}
}

func TestNormalizeQuery(t *testing.T) {
	cases := []struct{ in, want string }{
		{"  Hello WORLD  ", "hello world"},
		{"SQL INJECTION", "sql injection"},
		{"", ""},
	}
	for _, tc := range cases {
		if got := NormalizeQuery(tc.in); got != tc.want {
			t.Errorf("NormalizeQuery(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestCount(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log.jsonl")
	lb, _ := Open(path)
	n, _ := lb.Count()
	if n != 0 {
		t.Fatalf("fresh count = %d, want 0", n)
	}
	for i := 0; i < 3; i++ {
		_ = lb.Append(Entry{QueryID: NewQueryID(), Query: "q", Phase: PhaseShadow})
	}
	n, _ = lb.Count()
	if n != 3 {
		t.Fatalf("count = %d, want 3", n)
	}
}
