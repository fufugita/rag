// Package logbook implements the quiet-mode JSONL query log
// (quiet-criteria.md §5). Every query — from CLI, script, or callback — emits
// one JSON line to ~/.local/share/rag/log.jsonl, append-only.
//
// The schema is FIXED and additive-only: new fields may be added, but existing
// fields are never renamed or removed without a major version bump.
package logbook

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/oklog/ulid/v2"
)

// Phase is the rollout gate (quiet-criteria §7). Phase 1 = quiet.
type Phase string

const (
	PhaseShadow Phase = "quiet"
	PhaseStage1 Phase = "dev"
	PhaseStage2 Phase = "test"
	PhaseLive   Phase = "prod"
)

// CalledFrom is the provenance of a query call.
type CalledFrom string

const (
	CalledManual   CalledFrom = "manual"
	CalledAgent CalledFrom = "script"
	CalledHook     CalledFrom = "callback"
)

// Result is one retrieval hit.
type Result struct {
	ChunkID    string  `json:"chunk_id"`
	SourcePath string  `json:"source_path"`
	Section    string  `json:"section"`
	Score      float64 `json:"score"`
	Rank       int     `json:"rank"`
}

// Entry is one JSONL record (quiet-criteria §5.1 schema).
type Entry struct {
	TS              string     `json:"ts"`               // RFC3339 ms, UTC
	QueryID         string     `json:"query_id"`         // ULID, sortable
	SessionID       string     `json:"session_id"`       // session-YYYY-MM-DD-<short>
	Query           string     `json:"query"`            // raw query
	QueryNormalized string     `json:"query_normalized"` // lowercased + trimmed
	TopK            int        `json:"top_k"`
	Results         []Result   `json:"results"`
	CalledFrom      CalledFrom `json:"called_from"`
	DurationMS      int64      `json:"duration_ms"`
	Phase           Phase      `json:"phase"`
	PrevCorpusHash  string     `json:"prev_corpus_hash"`
	NewCorpusHash   string     `json:"new_corpus_hash"`
	ModelVersion    string     `json:"model_version"`
	Feedback        any        `json:"feedback"` // null in quiet
	Labelers        any        `json:"labelers"` // null in quiet
}

// Logbook writes append-only JSONL entries to a log file.
type Logbook struct {
	path string
	mu   sync.Mutex
}

// DefaultLogPath returns ~/.local/share/rag/log.jsonl.
func DefaultLogPath() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, ".local", "share", "rag", "log.jsonl")
	}
	return filepath.Join(".local", "share", "rag", "log.jsonl")
}

// Open creates (if needed) and returns a Logbook appending to path.
func Open(path string) (*Logbook, error) {
	if path == "" {
		path = DefaultLogPath()
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("logbook mkdir: %w", err)
	}
	// Open append-only; create if missing.
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, fmt.Errorf("logbook open %s: %w", path, err)
	}
	f.Close()
	return &Logbook{path: path}, nil
}

// Path returns the log file path.
func (l *Logbook) Path() string { return l.path }

// Append writes one entry as a JSON line (append-only, concurrency-safe).
func (l *Logbook) Append(e Entry) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	f, err := os.OpenFile(l.path, os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return fmt.Errorf("logbook append open: %w", err)
	}
	defer f.Close()
	b, err := json.Marshal(e)
	if err != nil {
		return fmt.Errorf("logbook marshal: %w", err)
	}
	if _, err := f.Write(append(b, '\n')); err != nil {
		return fmt.Errorf("logbook write: %w", err)
	}
	return nil
}

// NewQueryID returns a fresh sortable ULID query id.
func NewQueryID() string { return ulid.Make().String() }

// NewSessionID returns a session id like session-2026-08-03-ab12cd.
func NewSessionID() string {
	now := time.Now().UTC()
	short := ulid.Make().String()[:6]
	return fmt.Sprintf("session-%s-%s", now.Format("2006-01-02"), short)
}

// NormalizeQuery lowercases and trims a query (quiet-criteria §5
// query_normalized).
func NormalizeQuery(q string) string {
	return strings.TrimSpace(strings.ToLower(q))
}

// Count returns the number of log lines currently in the file.
func (l *Logbook) Count() (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	data, err := os.ReadFile(l.path)
	if err != nil {
		return 0, err
	}
	if len(data) == 0 {
		return 0, nil
	}
	n := 0
	for _, line := range strings.Split(string(data), "\n") {
		if strings.TrimSpace(line) != "" {
			n++
		}
	}
	return n, nil
}
