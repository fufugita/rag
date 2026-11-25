// Command rag-mcp exposes the rag store as an MCP server over stdio.
//
// Why this exists: `rag` is the only retrieval surface in the fleet that is a
// CLI rather than an MCP server. Every neighbour — deja, claude-mem, CBM,
// writeup-search — is a tool an agent can call the way it calls any other
// tool. rag was a process an agent had to remember to shell out to, and in
// four months no agent ever did.
//
// The transport is JSON-RPC 2.0 over stdio, newline-delimited, which is what
// the MCP stdio transport is. The protocol surface is deliberately small:
// initialize, tools/list, tools/call, ping. No resources, no prompts, no
// sampling — an agent needs to search a corpus, not negotiate capabilities.
//
// Everything is read-only. The server never indexes, never writes to the
// store, and never logs a query unless rag itself chooses to via its own
// logbook (--no-log defaults to false so usage is measurable, which is the
// whole point of the experiment this server enables).
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
)

const (
	serverName    = "rag"
	serverVersion = "1.0.0"
	// protocolVersion is the MCP revision this server implements. A client
	// that negotiates a different one still works: per the spec the server
	// answers with the version it supports and the client decides.
	protocolVersion = "2024-11-05"

	// maxContentBytes bounds one tool result. A snippet from the store is a
	// few hundred bytes; ten of them plus JSON is a few KB. The cap exists so
	// a corpus change can never push an agent's context over in one call.
	maxContentBytes = 32 * 1024
)

// ragBin is resolved once. An env override lets the test suite point at a
// stub instead of a live index (which would make the tests slow and stateful).
func ragBin() string {
	if v := os.Getenv("RAG_MCP_BIN"); v != "" {
		return v
	}
	return "rag"
}

type request struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type response struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// JSON-RPC 2.0 error codes used here.
const (
	codeParseError     = -32700
	codeInvalidRequest = -32600
	codeMethodNotFound = -32601
	codeInvalidParams  = -32602
	codeInternalError  = -32603
)

func main() {
	in := bufio.NewScanner(os.Stdin)
	// A tools/call result can be large; the default 64 KiB scanner limit
	// would silently drop long lines. 4 MiB is far above any legal message.
	in.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	out := bufio.NewWriter(os.Stdout)
	defer out.Flush()

	for in.Scan() {
		line := in.Bytes()
		if len(strings.TrimSpace(string(line))) == 0 {
			continue
		}
		var req request
		if err := json.Unmarshal(line, &req); err != nil {
			write(out, response{JSONRPC: "2.0", Error: &rpcError{codeParseError, "parse error"}})
			continue
		}
		resp, ok := handle(req)
		if !ok {
			continue // notification: no response is sent
		}
		write(out, resp)
	}
}

func write(w *bufio.Writer, r response) {
	b, err := json.Marshal(r)
	if err != nil {
		// Should be impossible: every Result here is plain JSON types. Emit a
		// minimal error rather than dying silently with the client waiting.
		b, _ = json.Marshal(response{JSONRPC: "2.0", ID: r.ID,
			Error: &rpcError{codeInternalError, "failed to encode response"}})
	}
	w.Write(b)
	w.WriteByte('\n')
	w.Flush()
}

func handle(req request) (response, bool) {
	// Notifications carry no id (absent or explicit null) and are never
	// answered — replying to one desynchronises the client's pairing of
	// request to response. This is enforced once, here, rather than in each
	// branch: a per-branch check leaves any branch that returns early (ping,
	// initialize, the notifications case) able to answer a notification.
	isNotification := len(req.ID) == 0 || string(req.ID) == "null"
	if isNotification && req.Method != "initialize" {
		// initialize is the one method a client may send without an id in
		// some SDKs; everything else is a true notification.
		return response{}, false
	}

	switch req.Method {
	case "initialize":
		return response{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{
			"protocolVersion": protocolVersion,
			"capabilities":    map[string]any{"tools": map[string]any{}},
			"serverInfo":      map[string]any{"name": serverName, "version": serverVersion},
		}}, true
	case "notifications/initialized", "initialized":
		return response{}, false
	case "ping":
		return response{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{}}, true
	case "tools/list":
		return response{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{"tools": tools()}}, true
	case "tools/call":
		// isNotification was already handled above; reaching here means the
		// request has an id and deserves a reply.
		return callTool(req), true
	default:
		return response{JSONRPC: "2.0", ID: req.ID,
			Error: &rpcError{codeMethodNotFound, "method not found: " + req.Method}}, true
	}
}

func tools() []map[string]any {
	return []map[string]any{
		{
			"name": "rag_search",
			"description": "Semantic search across the operator's whole knowledge base in one call: " +
				"SecondBrain wiki, claude-mem session observations, pentest writeups (PATT) and the CVE corpus. " +
				"Use this for conceptual or cross-corpus questions — 'what do I know about X', 'have I seen this before' — " +
				"and prefer a plain grep for an exact identifier, which embeddings rank poorly. " +
				"Returns ranked candidate contexts with source paths; they are context to read, not an answer.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query": map[string]any{
						"type":        "string",
						"description": "The question, in natural language.",
					},
					"top_k": map[string]any{
						"type":        "integer",
						"description": "How many candidates to return. Default 5, max 20.",
						"minimum":     1,
						"maximum":     20,
					},
					"corpus": map[string]any{
						"type": "string",
						"enum": []string{"all", "wiki", "writeups", "cve", "external-cves", "claude-mem", "sessions"},
						"description": "Restrict to one corpus. Default 'all' (everything except sessions, " +
							"which duplicate what the deja tool already covers).",
					},
				},
				"required": []string{"query"},
			},
		},
	}
}

func callTool(req request) response {
	var p struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(req.Params, &p); err != nil {
		return response{JSONRPC: "2.0", ID: req.ID,
			Error: &rpcError{codeInvalidParams, "invalid params"}}
	}
	if p.Name != "rag_search" {
		return response{JSONRPC: "2.0", ID: req.ID,
			Error: &rpcError{codeInvalidParams, "unknown tool: " + p.Name}}
	}

	var a struct {
		Query  string `json:"query"`
		TopK   int    `json:"top_k"`
		Corpus string `json:"corpus"`
	}
	if len(p.Arguments) > 0 {
		if err := json.Unmarshal(p.Arguments, &a); err != nil {
			return toolError(req, "invalid arguments: "+err.Error())
		}
	}
	a.Query = strings.TrimSpace(a.Query)
	if a.Query == "" {
		return toolError(req, "query is required and must not be empty")
	}
	if a.TopK <= 0 {
		a.TopK = 5
	}
	if a.TopK > 20 {
		a.TopK = 20
	}
	if a.Corpus == "" {
		a.Corpus = "all"
	}

	stdout, stderr, err := runRag(a.Query, a.TopK, a.Corpus)
	if err != nil {
		// A failed search is reported as tool output, not a protocol error:
		// the agent should see why and be able to try something else.
		msg := strings.TrimSpace(stderr)
		if msg == "" {
			msg = err.Error()
		}
		return toolError(req, "rag query failed: "+msg)
	}

	text := format(stdout, a.Query)
	if len(text) > maxContentBytes {
		text = text[:maxContentBytes] + "\n[truncated: result exceeded the size cap]"
	}
	return response{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{
		"content": []map[string]any{{"type": "text", "text": text}},
		"isError": false,
	}}
}

func toolError(req request, msg string) response {
	return response{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{
		"content": []map[string]any{{"type": "text", "text": msg}},
		"isError": true,
	}}
}

// runRag shells out to the rag binary. --no-log is deliberately NOT passed:
// the point of exposing this as an MCP is to find out whether agents use it,
// and the logbook is the instrument that answers that.
func runRag(query string, topK int, corpus string) (string, string, error) {
	args := []string{"query", query, "--top-k", strconv.Itoa(topK)}
	if corpus != "" && corpus != "all" {
		args = append(args, "--corpus", corpus)
	}
	cmd := exec.Command(ragBin(), args...)
	var out, errb strings.Builder
	cmd.Stdout = &out
	cmd.Stderr = &errb
	err := cmd.Run()
	return out.String(), errb.String(), err
}

// ragResult mirrors the JSON contract `rag query` emits.
type ragResult struct {
	Query   string `json:"query"`
	Results []struct {
		Rank       int     `json:"rank"`
		ChunkID    string  `json:"chunk_id"`
		SourcePath string  `json:"source_path"`
		Corpus     string  `json:"corpus"`
		Section    string  `json:"section"`
		Score      float64 `json:"score"`
		Snippet    string  `json:"snippet"`
	} `json:"results"`
	DurationMS   int    `json:"duration_ms"`
	ModelVersion string `json:"model_version"`
}

// format renders the CLI's JSON as compact text an agent can read directly.
// One line per hit keeps the shape predictable; the path is always present
// because the agent's next step is usually to open that file.
func format(raw, query string) string {
	var r ragResult
	if err := json.Unmarshal([]byte(raw), &r); err != nil {
		// Never swallow output: if the shape changed, hand back the raw text
		// rather than an empty result that reads as "nothing found".
		return "rag returned output this server could not parse; raw output follows:\n" + raw
	}
	if len(r.Results) == 0 {
		return fmt.Sprintf("no results for %q", query)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%d result(s) for %q (%.2fs)\n", len(r.Results), query, float64(r.DurationMS)/1000)
	for _, h := range r.Results {
		loc := h.SourcePath
		if h.Section != "" {
			loc += " · " + h.Section
		}
		snip := strings.Join(strings.Fields(h.Snippet), " ")
		fmt.Fprintf(&b, "\n%d. [%s %.3f] %s\n   %s\n", h.Rank, h.Corpus, h.Score, loc, snip)
	}
	return b.String()
}
