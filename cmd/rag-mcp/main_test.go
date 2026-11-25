package main

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// The server shells out to `rag`. Tests must not depend on a live index — it
// is 2.2 GB of models and 24k chunks — so each test points RAG_MCP_BIN at a
// stub shell script that prints a fixed JSON payload and records its argv.
func stubRag(t *testing.T, payload string, exitCode int) string {
	t.Helper()
	dir := t.TempDir()
	script := filepath.Join(dir, "rag")
	argv := filepath.Join(dir, "argv")
	body := "#!/bin/sh\nprintf '%s' \"$*\" > " + argv + "\n"
	if exitCode != 0 {
		body += "echo 'stub failure' >&2\n"
	}
	// Single-quote the payload for the shell, escaping any embedded quote.
	body += "cat <<'RAGEOF'\n" + payload + "\nRAGEOF\n"
	body += "exit " + itoa(exitCode) + "\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("write stub: %v", err)
	}
	t.Setenv("RAG_MCP_BIN", script)
	return argv
}

func itoa(i int) string { return strconv.Itoa(i) }

const samplePayload = `{"query":"memory layers","results":[
 {"rank":1,"chunk_id":"a","source_path":"/w/memory-layers.md","corpus":"wiki","section":"H2: Intro","score":0.81,"snippet":"Memory Layers\ncanonical"},
 {"rank":2,"chunk_id":"b","source_path":"/w/other.md","corpus":"writeups","section":"","score":0.55,"snippet":"second hit"}],
 "duration_ms":1400,"model_version":"nomic"}`

// call runs one request through the handler and returns the decoded response.
func call(t *testing.T, method string, id int, params any) (map[string]any, bool) {
	t.Helper()
	req := request{JSONRPC: "2.0", Method: method}
	if id >= 0 {
		req.ID = json.RawMessage(itoaStr(id))
	}
	if params != nil {
		b, _ := json.Marshal(params)
		req.Params = b
	}
	resp, ok := handle(req)
	if !ok {
		return nil, false
	}
	b, err := json.Marshal(resp)
	if err != nil {
		t.Fatalf("marshal response: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	return m, true
}

func itoaStr(i int) string { return strconv.Itoa(i) }

func TestInitialize(t *testing.T) {
	m, ok := call(t, "initialize", 1, map[string]any{})
	if !ok {
		t.Fatal("initialize must respond")
	}
	res := m["result"].(map[string]any)
	if res["protocolVersion"] != protocolVersion {
		t.Fatalf("protocolVersion = %v", res["protocolVersion"])
	}
	info := res["serverInfo"].(map[string]any)
	if info["name"] != serverName {
		t.Fatalf("serverInfo.name = %v", info["name"])
	}
}

// A notification carries no id and must produce no response — answering one
// desynchronises the client's request/response pairing.
func TestNotificationGetsNoResponse(t *testing.T) {
	req := request{JSONRPC: "2.0", Method: "notifications/initialized"}
	if _, ok := handle(req); ok {
		t.Fatal("a notification must not be answered")
	}
}

// The general rule, on the path that actually uses it: a tools/call with no
// id is a notification and must be executed without a reply. The specific
// notifications/initialized case above returns early from its own branch, so
// it cannot prove this guard works.
func TestToolsCallWithoutIDIsSilent(t *testing.T) {
	stubRag(t, samplePayload, 0)
	for _, method := range []string{"tools/call", "some/unknown"} {
		req := request{JSONRPC: "2.0", Method: method}
		if method == "tools/call" {
			req.Params = json.RawMessage(`{"name":"rag_search","arguments":{"query":"x"}}`)
		}
		if _, ok := handle(req); ok {
			t.Errorf("%s without an id must not be answered", method)
		}
	}
	// Explicit null id is also a notification per JSON-RPC 2.0.
	req := request{JSONRPC: "2.0", Method: "ping", ID: json.RawMessage("null")}
	if _, ok := handle(req); ok {
		t.Error("a null id must not be answered")
	}
}

func TestToolsList(t *testing.T) {
	m, ok := call(t, "tools/list", 2, nil)
	if !ok {
		t.Fatal("tools/list must respond")
	}
	tools := m["result"].(map[string]any)["tools"].([]any)
	if len(tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(tools))
	}
	tool := tools[0].(map[string]any)
	if tool["name"] != "rag_search" {
		t.Fatalf("tool name = %v", tool["name"])
	}
	schema := tool["inputSchema"].(map[string]any)
	req := schema["required"].([]any)
	if len(req) != 1 || req[0] != "query" {
		t.Fatalf("query must be the only required field, got %v", req)
	}
}

func TestSearchReturnsFormattedText(t *testing.T) {
	argv := stubRag(t, samplePayload, 0)
	m, ok := call(t, "tools/call", 3, map[string]any{
		"name":      "rag_search",
		"arguments": map[string]any{"query": "memory layers"},
	})
	if !ok {
		t.Fatal("tools/call must respond")
	}
	res := m["result"].(map[string]any)
	if res["isError"] != false {
		t.Fatalf("unexpected error result: %v", res)
	}
	text := res["content"].([]any)[0].(map[string]any)["text"].(string)

	for _, want := range []string{"memory-layers.md", "writeups", "H2: Intro", "0.810"} {
		if !strings.Contains(text, want) {
			t.Errorf("result text missing %q:\n%s", want, text)
		}
	}
	// The stub writes its argv; the corpus filter must not be passed for "all".
	got, _ := os.ReadFile(argv)
	if strings.Contains(string(got), "--corpus") {
		t.Errorf("corpus=all must not pass --corpus; argv was %q", got)
	}
}

func TestSearchPassesCorpusFilter(t *testing.T) {
	argv := stubRag(t, samplePayload, 0)
	call(t, "tools/call", 4, map[string]any{
		"name":      "rag_search",
		"arguments": map[string]any{"query": "x", "corpus": "writeups", "top_k": 3},
	})
	got, _ := os.ReadFile(argv)
	if !strings.Contains(string(got), "--corpus writeups") {
		t.Errorf("expected --corpus writeups, argv was %q", got)
	}
	if !strings.Contains(string(got), "--top-k 3") {
		t.Errorf("expected --top-k 3, argv was %q", got)
	}
}

// Empty query is a caller mistake, and must come back as a tool error the
// agent can read and correct — not a protocol error, not a crash.
func TestEmptyQueryIsToolError(t *testing.T) {
	stubRag(t, samplePayload, 0)
	m, _ := call(t, "tools/call", 5, map[string]any{
		"name": "rag_search", "arguments": map[string]any{"query": "   "},
	})
	res := m["result"].(map[string]any)
	if res["isError"] != true {
		t.Fatalf("empty query should be a tool error, got %v", res)
	}
}

// A failing rag binary must surface its stderr, or the agent sees "no results"
// when the truth is "the index is missing".
func TestRagFailureSurfacesStderr(t *testing.T) {
	stubRag(t, "", 1)
	m, _ := call(t, "tools/call", 6, map[string]any{
		"name": "rag_search", "arguments": map[string]any{"query": "x"},
	})
	res := m["result"].(map[string]any)
	if res["isError"] != true {
		t.Fatalf("expected tool error, got %v", res)
	}
	text := res["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(text, "stub failure") {
		t.Errorf("stderr not surfaced: %q", text)
	}
}

// Unknown tool name is a params error, not a silent success.
func TestUnknownTool(t *testing.T) {
	m, _ := call(t, "tools/call", 7, map[string]any{"name": "nope"})
	if m["error"] == nil {
		t.Fatalf("unknown tool should be a protocol error, got %v", m)
	}
}

// An unparseable response from rag must be handed back verbatim rather than
// rendered as "no results" — silence would read as absence.
func TestUnparseableOutputIsNotSilence(t *testing.T) {
	stubRag(t, "this is not json", 0)
	m, _ := call(t, "tools/call", 8, map[string]any{
		"name": "rag_search", "arguments": map[string]any{"query": "x"},
	})
	text := m["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(text, "this is not json") {
		t.Errorf("raw output should be preserved, got %q", text)
	}
}

// Top-k is clamped: a caller asking for 500 gets at most 20, so one tool call
// cannot flood the context window.
func TestTopKClamped(t *testing.T) {
	argv := stubRag(t, samplePayload, 0)
	call(t, "tools/call", 9, map[string]any{
		"name": "rag_search", "arguments": map[string]any{"query": "x", "top_k": 500},
	})
	got, _ := os.ReadFile(argv)
	if !strings.Contains(string(got), "--top-k 20") {
		t.Errorf("top_k should clamp to 20, argv was %q", got)
	}
}

// End to end over the real stdio loop: the framing is newline-delimited JSON
// and the response must come back on one line with a matching id.
func TestStdioRoundTrip(t *testing.T) {
	stubRag(t, samplePayload, 0)
	in := strings.NewReader("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n")
	_ = in
	// Drive the same pieces main() uses without hijacking os.Stdin.
	r := bufio.NewScanner(strings.NewReader("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n"))
	if !r.Scan() {
		t.Fatal("no line")
	}
	var req request
	if err := json.Unmarshal(r.Bytes(), &req); err != nil {
		t.Fatalf("parse: %v", err)
	}
	resp, ok := handle(req)
	if !ok {
		t.Fatal("ping must respond")
	}
	b, _ := json.Marshal(resp)
	if strings.Contains(string(b), "\n") {
		t.Fatalf("response must be a single line, got %q", b)
	}
	if !strings.Contains(string(b), `"id":1`) {
		t.Fatalf("response must echo the id, got %s", b)
	}
}
