// Package main_test covers the Phase 1a cobra scaffold: root help lists the
// three stubbed subcommands, and each stub prints the canonical "not yet
// implemented" message and exits 0. Real wiring lands in Phases 1b/1c/1d.
package main

import (
	"bytes"
	"strings"
	"testing"
)

// TestRoot_HelpListsSubcommands pins the cobra command tree shape.
// If a subcommand is renamed, removed, or hidden, this fails first.
func TestRoot_HelpListsSubcommands(t *testing.T) {
	cmd := newRootCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"--help"})

	if err := cmd.Execute(); err != nil {
		t.Fatalf("root --help failed: %v", err)
	}

	out := buf.String()
	for _, want := range []string{"index", "search", "stats", "embed"} {
		if !strings.Contains(out, want) {
			t.Errorf("root --help missing subcommand %q in output:\n%s", want, out)
		}
	}
}

// TestAllSubcommandsListed pins that all subcommands exist in the cobra tree.
// As of Phase 2 none are stubs — each is real.
func TestAllSubcommandsListed(t *testing.T) {
	cmd := newRootCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"--help"})
	if err := cmd.Execute(); err != nil {
		t.Fatalf("root --help failed: %v", err)
	}
	out := buf.String()
	for _, want := range []string{"index", "search", "stats", "embed", "eval", "doctor", "feedback", "dashboard", "query", "cve", "why", "autosync", "gate"} {
		if !strings.Contains(out, want) {
			t.Errorf("root --help missing subcommand %q in output:\n%s", want, out)
		}
	}
}

// TestCVENeedsArg pins the cve subcommand requires a query.
func TestCVENeedsArg(t *testing.T) {
	cmd := newRootCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"cve"})
	if err := cmd.Execute(); err == nil {
		t.Fatal("cve without args: Execute returned nil, want arg error")
	}
}

// TestIndexUnknownCorpusErrors pins that index validates the corpus name.
// `rag index` with no args defaults to the wiki corpus (valid since Phase 3);
// an unknown corpus name must error.
func TestIndexUnknownCorpusErrors(t *testing.T) {
	cmd := newRootCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"index", "not-a-corpus"})

	if err := cmd.Execute(); err == nil {
		t.Fatal("index with unknown corpus: Execute returned nil, want error")
	}
}

// TestVersionFlag pins the version string so a stray edit doesn't drift the
// Phase 1a marker. Bump the constant deliberately when you cut a real release.
func TestVersionFlag(t *testing.T) {
	cmd := newRootCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"--version"})

	if err := cmd.Execute(); err != nil {
		t.Fatalf("root --version failed: %v", err)
	}
	if got := strings.TrimSpace(buf.String()); got != "rag version "+version {
		t.Errorf("--version = %q, want %q", got, "rag version "+version)
	}
}

// TestEmbedSubcommandExists pins the embed subcommand to the cobra tree. The
// real wiring tests (golden parity, full inference) live in
// internal/embedder/embedder_test.go and require the ONNX model on disk.
func TestEmbedSubcommandExists(t *testing.T) {
	cmd := newRootCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"embed", "--help"})

	if err := cmd.Execute(); err != nil {
		t.Fatalf("embed --help failed: %v", err)
	}
	out := buf.String()
	for _, want := range []string{"embed", "--query", "--model-path"} {
		if !strings.Contains(out, want) {
			t.Errorf("embed --help missing %q in output:\n%s", want, out)
		}
	}
}

// TestPhaseShow verifies --phase prints the current phase.
func TestPhaseShow(t *testing.T) {
	cmd := newRootCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"--phase"})

	if err := cmd.Execute(); err != nil {
		t.Fatalf("--phase failed: %v", err)
	}
	out := strings.TrimSpace(buf.String())
	if out != "quiet" && out != "dev" && out != "test" && out != "prod" {
		t.Errorf("--phase output %q is not a valid phase name", out)
	}
}

// TestPhasePromoteNeedsAck verifies promotion without --phase-ack errors.
func TestPhasePromoteNeedsAck(t *testing.T) {
	cmd := newRootCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"--phase-set", "dev"})

	if err := cmd.Execute(); err == nil {
		t.Fatal("promotion without --phase-ack should error")
	}
}
