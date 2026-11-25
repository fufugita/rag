package imgembed

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/sugarme/tokenizer"
	"github.com/sugarme/tokenizer/model/bpe"
)

// MaxTokens is SigLIP's max token length (much shorter than Nomic's 8192).
const MaxTokens = 64

// Tokenizer wraps sugarme for SigLIP's BPE tokenizer.
type Tokenizer struct {
	tok *tokenizer.Tokenizer
}

// LoadTokenizer loads SigLIP's BPE tokenizer from tokenizer.json in modelDir.
//
// NOTE: sugarme's NewTokenizerFromFile is an unimplemented stub (returns nil),
// so we build the tokenizer from the config's vocab + merges directly. This
// unblocks the wiki-images corpus (SigLIP multimodal indexing).
func LoadTokenizer(modelDir string) (*Tokenizer, error) {
	path := filepath.Join(modelDir, "tokenizer.json")
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("tokenizer not found at %s: %w", path, err)
	}

	cfg, err := tokenizer.ConfigFromFile(path)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer config from %s: %w", path, err)
	}

	// Extract vocab + merges from the config's model block.
	modelCfg, ok := cfg.Model["vocab"].(map[string]interface{})
	if !ok {
		return nil, fmt.Errorf("tokenizer config has no vocab in model block")
	}
	vocab := make(map[string]int, len(modelCfg))
	for k, v := range modelCfg {
		// JSON numbers decode as float64.
		switch n := v.(type) {
		case float64:
			vocab[k] = int(n)
		case int:
			vocab[k] = n
		default:
			return nil, fmt.Errorf("tokenizer vocab value for %q is %T, want number", k, v)
		}
	}

	mergesRaw, ok := cfg.Model["merges"].([]interface{})
	if !ok {
		return nil, fmt.Errorf("tokenizer config has no merges in model block")
	}
	mergesData := make([]string, 0, len(mergesRaw))
	for _, m := range mergesRaw {
		// HuggingFace tokenizer.json merges are either "a b" strings OR
		// ["a","b"] arrays. Handle both.
		switch v := m.(type) {
		case string:
			mergesData = append(mergesData, v)
		case []interface{}:
			if len(v) != 2 {
				return nil, fmt.Errorf("tokenizer merge array has %d entries, want 2", len(v))
			}
			a, okA := v[0].(string)
			b, okB := v[1].(string)
			if !okA || !okB {
				return nil, fmt.Errorf("tokenizer merge array entries are %T/%T, want string", v[0], v[1])
			}
			mergesData = append(mergesData, a+" "+b)
		default:
			return nil, fmt.Errorf("tokenizer merge entry is %T, want string or [2]string", m)
		}
	}

	merges, err := bpe.CreateMerges(vocab, mergesData)
	if err != nil {
		return nil, fmt.Errorf("build merges: %w", err)
	}

	model := bpe.NewBPE(vocab, *merges)
	tok := tokenizer.NewTokenizer(model)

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
