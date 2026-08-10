package imgembed

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/sugarme/tokenizer"
)

// MaxTokens is SigLIP's max token length (much shorter than Nomic's 8192).
const MaxTokens = 64

// Tokenizer wraps sugarme for SigLIP's BPE tokenizer.
type Tokenizer struct {
	tok *tokenizer.Tokenizer
}

// LoadTokenizer loads SigLIP's BPE tokenizer from tokenizer.json in modelDir.
func LoadTokenizer(modelDir string) (*Tokenizer, error) {
	path := filepath.Join(modelDir, "tokenizer.json")
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("tokenizer not found at %s: %w", path, err)
	}

	tok := tokenizer.NewTokenizerFromFile(path)
	if tok == nil {
		return nil, fmt.Errorf("load tokenizer from %s: nil result", path)
	}

	return &Tokenizer{tok: tok}, nil
}

// Encode tokenizes text into token IDs, truncated to MaxTokens.
// Returns (ids, attentionMask, dropped, error) where dropped is the number
// of tokens that were truncated.
func (t *Tokenizer) Encode(text string) ([]int64, []int, int, error) {
	enc, err := t.tok.EncodeSingle(text, false) // no special tokens for SigLIP
	if err != nil {
		return nil, nil, 0, fmt.Errorf("encode: %w", err)
	}

	ids := enc.Ids
	dropped := 0
	if len(ids) > MaxTokens {
		dropped = len(ids) - MaxTokens
		ids = ids[:MaxTokens]
	}

	// Build attention mask from encoding.
	mask := enc.AttentionMask
	if len(mask) > MaxTokens {
		mask = mask[:MaxTokens]
	}

	// Convert ids to int64.
	ids64 := make([]int64, len(ids))
	for i, id := range ids {
		ids64[i] = int64(id)
	}

	return ids64, mask, dropped, nil
}
