package main

import (
	"fmt"
	"os"
	"rag/internal/chunker"
	"rag/internal/embedder"
)

func main() {
	e, err := embedder.New(embedder.DefaultModelDir())
	if err != nil { panic(err) }
	defer e.Close()
	c := chunker.New(chunker.DefaultOptions())
	items, _ := chunker.ReadCorpus("writeups", "")
	for i, item := range items {
		func() {
			defer func() {
				if r := recover(); r != nil {
					fmt.Printf("PANIC item %d: %s -> %v\n", i, item.SourcePath, r)
					os.Exit(1)
				}
			}()
			chunks, err := c.ChunkContent([]byte(item.Text), item.SourcePath)
			if err != nil { return }
			for _, ch := range chunks {
				_, verr := e.EmbedDocument(ch.Text)
				if verr != nil { fmt.Printf("EMBED ERR item %d: %s -> %v\n", i, item.SourcePath, verr); os.Exit(1) }
			}
		}()
		if i%40 == 0 { fmt.Printf("  %d/%d scanned\n", i, len(items)) }
	}
	fmt.Println("ALL ITEMS OK")
}
