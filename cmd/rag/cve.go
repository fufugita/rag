package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"
)

// cveLookupEntry is one line of nuclei's cves.json (structured CVE lookup).
type cveLookupEntry struct {
	ID   string `json:"ID"`
	Info struct {
		Name           string `json:"Name"`
		Severity       string `json:"Severity"`
		Description    string `json:"Description"`
		Classification struct {
			CVSSScore string `json:"CVSSScore"`
		} `json:"Classification"`
	} `json:"Info"`
	FilePath string `json:"file_path"`
}

func newCVECmd() *cobra.Command {
	var (
		limit    int
		severity string
		jsonOut  bool
	)
	cmd := &cobra.Command{
		Use:   "cve <CVE-ID-or-keyword>",
		Short: "Structured CVE lookup from the local nuclei-templates index",
		Long: `Search the local nuclei-templates CVE index (~/nuclei-templates/cves.json,
4207 CVEs) by CVE ID (exact or partial) or keyword (vendor, product, name).

  rag cve CVE-2023-1234          exact CVE lookup
  rag cve apache tomcat          keyword search (name/description)
  rag cve --severity critical "tomcat"   filter by severity

For semantic CVE search (find CVEs by concept), use: rag query --corpus cve.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			query := strings.TrimSpace(args[0])
			entries, err := loadCVEEntries()
			if err != nil {
				return err
			}

			q := strings.ToLower(query)
			var hits []cveLookupEntry
			for _, e := range entries {
				if severity != "" && !strings.EqualFold(e.Info.Severity, severity) {
					continue
				}
				id := strings.ToLower(e.ID)
				name := strings.ToLower(e.Info.Name)
				desc := strings.ToLower(e.Info.Description)
				if id == q || strings.Contains(id, q) || strings.Contains(name, q) || strings.Contains(desc, q) {
					hits = append(hits, e)
					if len(hits) >= limit {
						break
					}
				}
			}

			if len(hits) == 0 {
				fmt.Fprintf(cmd.OutOrStdout(), "no CVEs matched %q\n", query)
				return nil
			}

			if jsonOut {
				enc := json.NewEncoder(cmd.OutOrStdout())
				enc.SetIndent("", "  ")
				return enc.Encode(hits)
			}

			for _, e := range hits {
				cvss := e.Info.Classification.CVSSScore
				if cvss == "" {
					cvss = "-"
				}
				fmt.Fprintf(cmd.OutOrStdout(), "%s [%s] cvss=%s\n", e.ID, e.Info.Severity, cvss)
				fmt.Fprintf(cmd.OutOrStdout(), "  %s\n", e.Info.Name)
				if e.Info.Description != "" {
					fmt.Fprintf(cmd.OutOrStdout(), "  %s\n", truncate(e.Info.Description, 180))
				}
				fmt.Fprintf(cmd.OutOrStdout(), "  template: %s\n\n", e.FilePath)
			}
			return nil
		},
	}
	cmd.Flags().IntVar(&limit, "limit", 10, "max results (default 10)")
	cmd.Flags().StringVar(&severity, "severity", "", "filter: critical|high|medium|low|info")
	cmd.Flags().BoolVar(&jsonOut, "json", false, "JSON output")
	return cmd
}

// loadCVEEntries reads all CVEs from nuclei's cves.json.
func loadCVEEntries() ([]cveLookupEntry, error) {
	path := nucleiCVEsFilePath()
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer f.Close()
	var out []cveLookupEntry
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 1024*1024)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var e cveLookupEntry
		if err := json.Unmarshal(line, &e); err != nil {
			continue
		}
		if e.ID != "" {
			out = append(out, e)
		}
	}
	return out, sc.Err()
}

func nucleiCVEsFilePath() string {
	if d, err := os.UserHomeDir(); err == nil {
		return filepath.Join(d, "nuclei-templates", "cves.json")
	}
	return filepath.Join("nuclei-templates", "cves.json")
}

// truncate limits a string to n chars with ellipsis.
func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
