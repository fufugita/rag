package phase

import (
	"os"
	"path/filepath"
	"testing"
)

func TestParseAndString(t *testing.T) {
	tests := []struct {
		input string
		want  Phase
	}{
		{"quiet", Shadow},
		{"dev", Stage1},
		{"test", Stage2},
		{"prod", Live},
		{"invalid", Shadow}, // returns Shadow + error
	}
	for _, tt := range tests {
		got, err := Parse(tt.input)
		if tt.input == "invalid" {
			if err == nil {
				t.Errorf("Parse(%q) expected error", tt.input)
			}
			continue
		}
		if err != nil {
			t.Errorf("Parse(%q) unexpected error: %v", tt.input, err)
			continue
		}
		if got != tt.want {
			t.Errorf("Parse(%q) = %v, want %v", tt.input, got, tt.want)
		}
		if got.String() != tt.input {
			t.Errorf("%v.String() = %q, want %q", got, got.String(), tt.input)
		}
	}
}

func TestAtLeast(t *testing.T) {
	if !Stage2.AtLeast(Shadow) {
		t.Error("test should be at least quiet")
	}
	if !Stage2.AtLeast(Stage2) {
		t.Error("test should be at least test")
	}
	if Stage1.AtLeast(Stage2) {
		t.Error("dev should NOT be at least test")
	}
	if Shadow.AtLeast(Shadow) {
		// edge case: quiet is at least quiet — this is true
	}
}

func TestOpenDefault(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "phase.json")

	// First open: creates default quiet state.
	m, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if m.Current() != Shadow {
		t.Errorf("default phase = %v, want quiet", m.Current())
	}

	// File should not exist yet (lazy create).
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Error("phase.json should not exist until first Set()")
	}
}

func TestSetAndGet(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "phase.json")

	m, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	// Promote to dev.
	if err := m.Set(Stage1, "operator", ""); err != nil {
		t.Fatalf("Set dev: %v", err)
	}
	if m.Current() != Stage1 {
		t.Errorf("phase after set = %v, want dev", m.Current())
	}

	// File should exist now.
	if _, err := os.Stat(path); err != nil {
		t.Errorf("phase.json should exist after Set(): %v", err)
	}

	// Re-open and verify persistence.
	m2, err := Open(path)
	if err != nil {
		t.Fatalf("re-Open: %v", err)
	}
	if m2.Current() != Stage1 {
		t.Errorf("re-opened phase = %v, want dev", m2.Current())
	}

	// Promote to prod.
	if err := m2.Set(Live, "operator", "all gates passed"); err != nil {
		t.Fatalf("Set prod: %v", err)
	}
	if m2.Current() != Live {
		t.Errorf("phase after live = %v, want prod", m2.Current())
	}

	// Demote back to quiet.
	if err := m2.Set(Shadow, "operator", "regression detected"); err != nil {
		t.Fatalf("demote: %v", err)
	}
	if m2.Current() != Shadow {
		t.Errorf("phase after demote = %v, want quiet", m2.Current())
	}
}

func TestNames(t *testing.T) {
	if len(Names) != 4 {
		t.Errorf("Names has %d entries, want 4", len(Names))
	}
	for p, name := range Names {
		p2, err := Parse(name)
		if err != nil {
			t.Errorf("Parse(%q) error: %v", name, err)
			continue
		}
		if p2 != p {
			t.Errorf("Parse(%q) = %v, want %v", name, p2, p)
		}
	}
}
