// Command rag is the single binary entry point for the local-first RAG system.
//
// Phase 1a (this file) wires only the cobra skeleton: root command plus three
// stubbed subcommands (index, search, stats). Each stub prints a "not yet
// implemented" message and exits 0 — the shape is right, the behavior is
// deferred to Phases 1b/1c/1d.
//
// All real wiring lives behind these stubs:
//   - index  -> Phase 1c (chunker + indexer + Chroma upsert)
//   - search -> Phase 1d (embedder + Chroma query + quiet JSONL logging)
//   - stats  -> Phase 1d (corpus / eval / phase visibility)
package main

import (
	"fmt"
	"io"
	"os"

	"github.com/spf13/cobra"

	"rag/internal/phase"
)

// version is overridden by the build linker via -ldflags at release time.
// Phase 1a/1b pin it to a literal so the binary is reproducible.
const version = "0.3.0-phase4b"

func main() {
	if err := newRootCmd().Execute(); err != nil {
		fmt.Fprintln(cmdErrWriter, err)
		os.Exit(1)
	}
}

var cmdErrWriter io.Writer = os.Stderr

// newRootCmd builds the cobra command tree. Extracted as a factory so tests
// can inspect the tree without invoking main() or pulling stdout/stderr.
func newRootCmd() *cobra.Command {
	var (
		phaseSet  string
		phaseAck  bool
		phaseShow bool
	)

	root := &cobra.Command{
		Use:   "rag",
		Short: "Local-first semantic memory for pentest and research work",
		Long: `rag is a single static binary that indexes your wiki, mempalace, and
research corpus, embeds it in-process via ONNX (Nomic-embed-text-v1.5, 768-dim),
and stores it in a local Chroma database (sqlite backend).

The default mode is "quiet": searches are logged but never influence the
calling agent. Live-mode gating is enforced via:

    rag --phase-set <phase> --phase-ack

where <phase> ∈ {quiet, dev, test, live}.`,
		Version:      version,
		SilenceUsage: true, // don't dump --help on a flag parse error
		RunE: func(cmd *cobra.Command, args []string) error {
			// Handle --phase-set: promote or demote the rollout phase.
			// Promotion (level increase) requires --phase-ack; demotion is free.
			if phaseSet != "" {
				p, err := phase.Parse(phaseSet)
				if err != nil {
					return err
				}
				mgr, err := phase.Open(phase.DefaultPath())
				if err != nil {
					return fmt.Errorf("open phase state: %w", err)
				}
				cur := mgr.Current()
				if p.Level() > cur.Level() && !phaseAck {
					return fmt.Errorf("promotion from %s to %s requires --phase-ack", cur, p)
				}
				if err := mgr.Set(p, "operator", ""); err != nil {
					return fmt.Errorf("set phase: %w", err)
				}
				action := "promoted"
				if p.Level() < cur.Level() {
					action = "demoted"
				}
				fmt.Fprintf(cmd.OutOrStdout(), "%s from %s to %s\n", action, cur, p)
				return nil
			}

			// Handle --phase: show current phase.
			if phaseShow {
				mgr, err := phase.Open(phase.DefaultPath())
				if err != nil {
					return fmt.Errorf("open phase state: %w", err)
				}
				fmt.Fprintln(cmd.OutOrStdout(), mgr.Current())
				return nil
			}

			// No flags, no subcommand — show help.
			return cmd.Help()
		},
	}

	root.PersistentFlags().StringVar(&phaseSet, "phase-set", "", "promote or demote to phase (quiet|dev|test|live)")
	root.PersistentFlags().BoolVar(&phaseAck, "phase-ack", false, "confirm phase change (required with --phase-set)")
	root.PersistentFlags().BoolVar(&phaseShow, "phase", false, "show current phase and exit")

	root.AddCommand(newIndexCmd())
	root.AddCommand(newSearchCmd())
	root.AddCommand(newStatsCmd())
	root.AddCommand(newEmbedCmd())
	root.AddCommand(newEvalCmd())
	root.AddCommand(newDoctorCmd())
	root.AddCommand(newFeedbackCmd())
	root.AddCommand(newDashboardCmd())
	root.AddCommand(newQueryCmd())
	root.AddCommand(newCVECmd())
	root.AddCommand(newWhyCmd())
	root.AddCommand(newAutosyncCmd())
	root.AddCommand(newGateCmd())

	return root
}
