package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
)

// sha256HexStr returns the lowercase hex SHA-256 of data.
func sha256HexStr(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// joinJSON serializes a string slice to JSON (for the store's linked_pages).
func joinJSON(items []string) string {
	if len(items) == 0 {
		return ""
	}
	b, err := json.Marshal(items)
	if err != nil {
		return ""
	}
	return string(b)
}

// baseName returns the final path component (for dashboard source labels).
func baseName(p string) string {
	for i := len(p) - 1; i >= 0; i-- {
		if p[i] == '/' {
			return p[i+1:]
		}
	}
	return p
}

// shortHash truncates a sha256 hex to 12 chars + "..." for display.
func shortHash(h string) string {
	if len(h) <= 12 {
		return h
	}
	return h[:12] + "..."
}
