// Package phase manages the rollout gate state for the RAG system.
// Phases progress: quiet → dev → test → live. Each transition
// is manual (operator runs `rag --phase-set <phase> --phase-ack`).
//
// Shadow-criteria §7 defines the gates between phases.
package phase

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
)

// Phase represents a rollout gate level.
type Phase int

const (
	Shadow Phase = iota // log-only, no injection (Phase 1)
	Stage1              // script opt-in (Phase 4b)
	Stage2              // auto-called via callback (Phase 4c)
	Live                // unconditional injection (Phase 4c+)
)

// Names maps Phase values to their string names.
var Names = map[Phase]string{
	Shadow: "quiet",
	Stage1: "dev",
	Stage2: "test",
	Live:   "prod",
}

// Parse converts a string name to a Phase value.
func Parse(s string) (Phase, error) {
	for p, name := range Names {
		if name == s {
			return p, nil
		}
	}
	return Shadow, fmt.Errorf("unknown phase %q (valid: quiet, dev, test, prod)", s)
}

// String returns the phase name.
func (p Phase) String() string {
	if name, ok := Names[p]; ok {
		return name
	}
	return "unknown"
}

// Level returns the numeric level (0-3) for comparison.
func (p Phase) Level() int { return int(p) }

// AtLeast returns true if this phase is >= the required phase.
func (p Phase) AtLeast(required Phase) bool { return p.Level() >= required.Level() }

// state is the on-disk JSON structure.
type state struct {
	Phase   string `json:"phase"`
	AckedBy string `json:"acked_by,omitempty"`
	AckedAt string `json:"acked_at,omitempty"`
	Reason  string `json:"reason,omitempty"`
	Version int    `json:"version"`
}

// Manager persists and queries the current phase.
type Manager struct {
	path string
	mu   sync.RWMutex
	cur  Phase
	s    state
}

// DefaultPath returns ~/.local/share/rag/phase.json.
func DefaultPath() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, ".local", "share", "rag", "phase.json")
	}
	return filepath.Join(".local", "share", "rag", "phase.json")
}

// Open loads (or creates) the phase state from path.
func Open(path string) (*Manager, error) {
	if path == "" {
		path = DefaultPath()
	}
	m := &Manager{path: path, cur: Shadow}

	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			// Default to quiet.
			m.s = state{Phase: "quiet", Version: 1}
			return m, nil
		}
		return nil, fmt.Errorf("read phase state: %w", err)
	}

	var s state
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("parse phase state: %w", err)
	}
	p, err := Parse(s.Phase)
	if err != nil {
		return nil, err
	}
	m.cur = p
	m.s = s
	return m, nil
}

// Current returns the current phase.
func (m *Manager) Current() Phase {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.cur
}

// Set promotes or demotes to a new phase. ack is the operator identity
// (e.g. "operator"), reason is optional (required for demotion).
func (m *Manager) Set(new Phase, ack, reason string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.cur = new
	m.s.Phase = new.String()
	m.s.AckedBy = ack
	m.s.Reason = reason

	// Persist.
	if err := os.MkdirAll(filepath.Dir(m.path), 0o755); err != nil {
		return fmt.Errorf("create phase dir: %w", err)
	}
	data, err := json.MarshalIndent(m.s, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal phase state: %w", err)
	}
	if err := os.WriteFile(m.path, data, 0o644); err != nil {
		return fmt.Errorf("write phase state: %w", err)
	}
	return nil
}

// PhaseFile returns the path to the phase state file.
func (m *Manager) PhaseFile() string { return m.path }
