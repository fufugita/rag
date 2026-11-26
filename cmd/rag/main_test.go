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
//
// The phase state lives under $HOME, so this test used to read and write the
// developer's real phase.json: it asserted only that the command errored, and
// from an already-promoted phase `--phase-set dev` is a no-op rather than a
// promotion, so it passed on a fresh box and failed on a machine at dev.
// Point $HOME at a temp dir so the test starts from a known phase (shadow)
// and leaves the operator's state alone.
func TestPhasePromoteNeedsAck(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	cmd := newRootCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"--phase-set", "dev"})

	if err := cmd.Execute(); err == nil {
		t.Fatal("promotion without --phase-ack should error")
	}

	// With the ack, the same promotion must succeed.
	cmd = newRootCmd()
	buf.Reset()
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"--phase-set", "dev", "--phase-ack"})
	if err := cmd.Execute(); err != nil {
		t.Fatalf("promotion with --phase-ack failed: %v", err)
	}
}

// `rag index all` used to walk every corpus with root="all", because "all" is
// not a known corpus and so fell through to the bare-directory branch. The run
// died on the first corpus with `lstat all: no such file or directory`, leaving
// whichever corpora were never reached stale — which is how claude-mem sat four
// months behind while the daily wiki job looked healthy.
func TestIndexAllIsACorpusSelectorNotADirectory(t *testing.T) {
	// The parser must accept "all" without demanding a directory. Reaching the
	// "no items" path proves it got past validation and started reading.
	cmd := newIndexCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"all", "--dry-run", "--store-path", t.TempDir() + "/none.db"})

	err := cmd.Execute()
	if err != nil && strings.Contains(err.Error(), "lstat all") {
		t.Fatalf("index all treated \"all\" as a directory: %v", err)
	}
	if err != nil && strings.Contains(err.Error(), "unknown corpus") {
		t.Fatalf("index all rejected the \"all\" selector: %v", err)
	}
}

// A directory alongside "all" cannot apply to every corpus: claude-mem reads a
// database and cve reads a nuclei dump, so there is no root to give them. It is
// rejected rather than silently ignored.
func TestIndexAllRejectsDirectoryArgument(t *testing.T) {
	cmd := newIndexCmd()
	buf := &bytes.Buffer{}
	cmd.SetOut(buf)
	cmd.SetErr(buf)
	cmd.SetArgs([]string{"all", "/tmp/somewhere", "--dry-run"})

	err := cmd.Execute()
	if err == nil {
		t.Fatal("index all with a directory should be rejected")
	}
	if !strings.Contains(err.Error(), "takes no directory") {
		t.Fatalf("unexpected error: %v", err)
	}
}

// A file whose chunk failed to embed must not be recorded with its real hash.
// The incremental path compares the stored hash to decide "unchanged"; storing
// the real hash while a chunk is missing means the file is never revisited and
// the chunk is lost for good (seen 2026-11-26: a 47-chunk file kept 46).
func TestStoredFileHashIsBlankWhenAnEmbedFailed(t *testing.T) {
	const real = "abc123"
	if got := storedFileHash(real, 0); got != real {
		t.Errorf("no failures: got %q, want the real hash", got)
	}
	for _, n := range []int{1, 2, 47} {
		if got := storedFileHash(real, n); got != "" {
			t.Errorf("%d failed chunks: got %q, want blank so the file retries", n, got)
		}
	}
}
