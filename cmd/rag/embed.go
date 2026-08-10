package main

import (
	"fmt"
	"io"
	"os"

	"github.com/spf13/cobra"

	"rag/internal/embedder"
)

func newEmbedCmd() *cobra.Command {
	var (
		query bool
	)
	cmd := &cobra.Command{
		Use:   "embed <text>",
		Short: "Embed a single string with the Nomic v1.5 ONNX model",
		Long: `Embed the supplied text using the in-process Nomic-embed-text-v1.5
ONNX model. By default the search_document: prefix is applied (suitable for
indexing). Pass --query to use the search_query: prefix (suitable for retrieval).

Prints the vector dimension and the first 5 values.

Model location: "~/.local/share/rag/models/nomic-embed-text-v1.5/"
(override with --model-path).`,
		RunE: func(cmd *cobra.Command, args []string) error {
			if len(args) == 0 {
				return cmd.Usage()
			}
			modelDir := embedder.DefaultModelDir()
			if embedModelPath != "" {
				modelDir = embedModelPath
			}
			e, err := embedder.New(modelDir)
			if err != nil {
				return fmt.Errorf("load embedder: %w", err)
			}
			defer e.Close()

			input := args[0]
			var v []float32
			if query {
				v, err = e.EmbedQuery(input)
			} else {
				v, err = e.EmbedDocument(input)
			}
			if err != nil {
				return fmt.Errorf("embed: %w", err)
			}
			out := cmd.OutOrStdout()
			if out == nil {
				out = io.Writer(os.Stdout)
			}
			fmt.Fprintf(out, "Dimension: %d\n", e.Dim())
			fmt.Fprintf(out, "Model:     %s\n", e.ModelVersion())
			fmt.Fprintf(out, "Prefix:    %s\n", prefixLabel(query))
			fmt.Fprintf(out, "First 5:   %s\n", formatFloats(v[:min(5, len(v))]))
			return nil
		},
	}
	cmd.Flags().BoolVar(&query, "query", false, "use search_query: prefix (embedding for retrieval)")
	cmd.Flags().StringVar(&embedModelPath, "model-path", "", "override model directory (default: ~/.local/share/rag/models/nomic-embed-text-v1.5)")
	return cmd
}

var embedModelPath string

func prefixLabel(query bool) string {
	if query {
		return "search_query:"
	}
	return "search_document:"
}

func formatFloats(v []float32) string {
	if len(v) == 0 {
		return "[]"
	}
	s := "["
	for i, x := range v {
		if i > 0 {
			s += ", "
		}
		s += fmt.Sprintf("%.6f", x)
	}
	s += "]"
	return s
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
