package logbook

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"time"
)

// Feedback is an operator judgment on a logged query (quiet-criteria §5.1).
type Feedback string

const (
	FeedbackUseful     Feedback = "useful"
	FeedbackNotUseful  Feedback = "not-useful"
	FeedbackPartial    Feedback = "partial"
	FeedbackRelevant   Feedback = "relevant"
	FeedbackIrrelevant Feedback = "irrelevant"
	FeedbackWrong      Feedback = "wrong"
)

// Labeler identifies who labelled a query and when.
type Labeler struct {
	Label string `json:"label"`
	By    string `json:"by"`
	TS    string `json:"ts"`
}

// ApplyFeedback updates the log.jsonl line matching queryID with the given
// feedback + labeler. Idempotent: a repeat label by the same `by` overwrites.
// Returns the updated entry, or an error if queryID is not found.
func (l *Logbook) ApplyFeedback(queryID string, fb Feedback, by string) (Entry, error) {
	l.mu.Lock()
	defer l.mu.Unlock()

	if by == "" {
		by = "operator"
	}
	now := time.Now().UTC().Format("2006-01-02T15:04:05.000Z")

	lines, err := os.ReadFile(l.path)
	if err != nil {
		return Entry{}, err
	}

	var out [][]byte
	updated := false
	var updatedEntry Entry
	for _, line := range splitLines(lines) {
		var e Entry
		if err := json.Unmarshal(line, &e); err != nil {
			// Keep malformed lines as-is (append-only integrity).
			out = append(out, line)
			continue
		}
		if e.QueryID == queryID {
			// Set/overwrite feedback + labelers.
			e.Feedback = string(fb)
			// Merge labeler: replace existing by this `by`, else append.
			var labelers []Labeler
			if arr, ok := e.Labelers.([]any); ok {
				for _, item := range arr {
					if m, ok := item.(map[string]any); ok {
						if m["by"] == by {
							continue // will be replaced
						}
						labelers = append(labelers, Labeler{
							Label: fmt.Sprint(m["label"]),
							By:    fmt.Sprint(m["by"]),
							TS:    fmt.Sprint(m["ts"]),
						})
					}
				}
			}
			labelers = append(labelers, Labeler{Label: string(fb), By: by, TS: now})
			e.Labelers = labelers
			updatedEntry = e
			updated = true
		}
		b, err := json.Marshal(e)
		if err != nil {
			return Entry{}, err
		}
		out = append(out, b)
	}

	if !updated {
		return Entry{}, fmt.Errorf("query_id %s not found in %s", queryID, l.path)
	}

	// Rewrite atomically (temp + rename).
	tmp := l.path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return Entry{}, err
	}
	w := bufio.NewWriter(f)
	for _, b := range out {
		if _, err := w.Write(append(b, '\n')); err != nil {
			f.Close()
			os.Remove(tmp)
			return Entry{}, err
		}
	}
	if err := w.Flush(); err != nil {
		f.Close()
		os.Remove(tmp)
		return Entry{}, err
	}
	f.Close()
	if err := os.Rename(tmp, l.path); err != nil {
		return Entry{}, err
	}
	return updatedEntry, nil
}

// splitLines splits bytes on '\n', dropping trailing empty.
func splitLines(data []byte) [][]byte {
	var out [][]byte
	start := 0
	for i, b := range data {
		if b == '\n' {
			if i > start {
				out = append(out, data[start:i])
			}
			start = i + 1
		}
	}
	if start < len(data) {
		out = append(out, data[start:])
	}
	return out
}

// Entries reads all log entries (for dashboards / feedback listing).
func (l *Logbook) Entries() ([]Entry, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	data, err := os.ReadFile(l.path)
	if err != nil {
		return nil, err
	}
	var out []Entry
	for _, line := range splitLines(data) {
		var e Entry
		if err := json.Unmarshal(line, &e); err != nil {
			continue
		}
		out = append(out, e)
	}
	return out, nil
}
