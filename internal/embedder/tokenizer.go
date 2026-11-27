package embedder

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sugarme/tokenizer"
	"github.com/sugarme/tokenizer/decoder"
	"github.com/sugarme/tokenizer/model/wordpiece"
	"github.com/sugarme/tokenizer/normalizer"
	"github.com/sugarme/tokenizer/pretokenizer"
	"github.com/sugarme/tokenizer/processor"
)

// MaxInputTokens is the safe inference ceiling for the Nomic ONNX export.
//
// The model config advertises 8192, but the ONNX export's rotary-embedding
// (RoPE) buffer is fixed-size and inference FAILS for non-matching lengths
// (verified: 4096/5120/6000 OK; 4097/6144/8191/8192 crash with a shape
// mismatch in the Cos node). 4096 is a power of two that works reliably and
// covers the wiki corpus: avg file ~15KB ≈ ~3.8K tokens; only the >100KB tail
// exceeds it. Inputs longer than this are truncated (with a warning written to
// stderr) before inference.
const MaxInputTokens = 4096

// SessionLenBucket rounds a sequence length UP to the next multiple of
// sessionLenGranularity. The ONNX session cache is keyed by this bucketed
// length, so inputs of similar size share one session — essential for both
// performance (session creation ~350ms) and correctness (reusing ONE session
// across different raw lengths triggers an ORT buffer-reuse panic). Padding a
// short input to the bucket length is harmless: attention_mask is all-1s only
// over the real tokens and 0 over the pad (the model pools over the mask).
const sessionLenGranularity = 256

// SessionBucket returns the bucketed sequence length for a raw token count.
func SessionBucket(n int) int {
	if n <= 0 {
		return 256
	}
	b := (n + sessionLenGranularity - 1) / sessionLenGranularity * sessionLenGranularity
	if b > MaxInputTokens {
		b = MaxInputTokens
	}
	return b
}

// Tokenizer wraps a sugarme tokenizer configured to match Nomic's
// tokenizer.json (BERT WordPiece, lowercase, BertNormalizer, BertPreTokenizer,
// [CLS]/[SEP] post-processing). It is NOT loaded directly from tokenizer.json
// because sugarme's NewTokenizerFromFile is unimplemented; instead we build the
// pipeline from vocab.txt using the same components the HF config declares.
type Tokenizer struct {
	tk *tokenizer.Tokenizer
	// padID pads an odd-length sequence to even length. See Encode.
	padID int
}

// LoadTokenizer builds a Nomic-compatible BERT WordPiece tokenizer from the
// vocab.txt in modelDir. vocab.txt is the canonical source of truth; the
// tokenizer.json (also present) is used only by the Python reference harness.
func LoadTokenizer(modelDir string) (*Tokenizer, error) {
	vocabPath := filepath.Join(modelDir, "vocab.txt")
	if _, err := os.Stat(vocabPath); err != nil {
		return nil, fmt.Errorf("vocab.txt not found at %s: %w", vocabPath, err)
	}

	// Nomic uses [UNK] as the unknown token (id 100).
	model, err := wordpiece.NewWordPieceFromFile(vocabPath, "[UNK]")
	if err != nil {
		return nil, fmt.Errorf("wordpiece from %s: %w", vocabPath, err)
	}

	tk := tokenizer.NewTokenizer(model)

	// BertNormalizer(cleanText=true, lowercase=true, handleChineseChars=true,
	// stripAccents=FALSE).
	//
	// stripAccents=false is a deliberate deviation from the HF config
	// (strip_accents=null => derived true). sugarme/tokenizer v0.3.0's
	// RemoveAccents panics with "slice bounds out of range [:N] with capacity
	// M" on certain unicode inputs (observed on the XSS writeups file — the
	// normalizer's TransformRange hits an invalid slice). Accent stripping is
	// not material for an English pentest corpus, so we disable it to avoid
	// the library bug entirely. (The model still sees near-identical tokens;
	// golden-parity test confirms vectors are unchanged for ASCII inputs.)
	bn := normalizer.NewBertNormalizer(true, true, true, false)
	tk.WithNormalizer(bn)

	// BertPreTokenizer splits on whitespace and punctuation (WordPiece expects
	// punctuation to be its own token).
	tk.WithPreTokenizer(pretokenizer.NewBertPreTokenizer())

	// [CLS] ... [SEP] post-processing (BERT template).
	sepID, ok := tk.TokenToId("[SEP]")
	if !ok {
		return nil, errors.New("vocab.txt missing [SEP] token")
	}
	clsID, ok := tk.TokenToId("[CLS]")
	if !ok {
		return nil, errors.New("vocab.txt missing [CLS] token")
	}
	tk.WithPostProcessor(processor.NewBertProcessing(
		processor.PostToken{Id: sepID, Value: "[SEP]"},
		processor.PostToken{Id: clsID, Value: "[CLS]"},
	))

	padID, ok := tk.TokenToId("[PAD]")
	if !ok {
		return nil, errors.New("vocab.txt missing [PAD] token")
	}

	// Register the BERT special tokens so they are never split.
	for _, sp := range []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"} {
		tk.AddSpecialTokens([]tokenizer.AddedToken{tokenizer.NewAddedToken(sp, true)})
	}

	// WordPiece decoder (for Decode; not used at embed time but keeps round-trips sane).
	tk.WithDecoder(decoder.DefaultWordpieceDecoder())

	return &Tokenizer{tk: tk, padID: padID}, nil
}

// Encode tokenizes text into token IDs, applying Nomic's special-token
// post-processing (adds [CLS]/[SEP]). The result is truncated to
// MaxInputTokens if it exceeds the window; truncation returns the number of
// tokens dropped (0 if none) so callers can warn.
func (t *Tokenizer) Encode(text string) (ids []int, attention []int, dropped int, err error) {
	input := tokenizer.NewSingleEncodeInput(tokenizer.NewInputSequence(text))
	enc, err := t.tk.Encode(input, true) // addSpecialTokens=true
	if err != nil {
		return nil, nil, 0, fmt.Errorf("encode: %w", err)
	}
	ids = enc.GetIds()
	attention = enc.GetAttentionMask()

	// Defensive hardening against sugarme/tokenizer bugs:
	//  1. GetIds()/GetAttentionMask() can return slices whose len > cap (an
	//     invalid Go slice — re-slicing them panics with "slice bounds out of
	//     range [:N] with capacity M"). Copy into fresh slices so we never
	//     touch the library's backing arrays.
	//  2. Ids and AttentionMask can diverge in length (observed ids=1215,
	//     mask=1212). We never pad, so the correct mask is all-1s; rebuild it
	//     from the ids length if it doesn't match.
	idsCopy := make([]int, len(ids))
	copy(idsCopy, ids)
	ids = idsCopy

	if len(attention) != len(ids) {
		attention = make([]int, len(ids))
		for i := range attention {
			attention[i] = 1
		}
	} else {
		attCopy := make([]int, len(attention))
		copy(attCopy, attention)
		attention = attCopy
	}

	if len(ids) > MaxInputTokens {
		dropped = len(ids) - MaxInputTokens
		ids = ids[:MaxInputTokens]
		attention = attention[:MaxInputTokens]
	}

	// Pad an odd-length sequence to even length.
	//
	// ONNX Runtime's CPU EP fails a Mul node inside the rotary embedding with
	// "Attempting to broadcast an axis by a dimension other than 1. N by N+1"
	// for ODD sequence lengths in some size bands, and succeeds for the even
	// length one either side of it. Measured 2026-11-26 on nomic-embed-text
	// v1.5 fp16: every odd length in 2695..2711 failed and every even length
	// passed; 2047 and 2049 failed while 2048, 2100 and 4096 passed. The same
	// input failed 8/8 runs, so it is deterministic, and adding a single token
	// to a failing input (2703 -> 2704) made it succeed. It tracks the length
	// parity, not the content.
	//
	// One [PAD] with mask 0 restores the even parity. [PAD] is weighted 0 by
	// the attention mask, so mean-pooling over it leaves the vector unchanged:
	// this is a workaround for the graph, not a change of semantics.
	if len(ids)%2 == 1 {
		ids = append(ids, t.padID)
		attention = append(attention, 0)
	}
	return ids, attention, dropped, nil
}

// tokenTypeIDs returns an all-zero token_type_ids vector (length n). Nomic's
// model is single-sentence; token_type_ids is required by the graph but always 0.
func tokenTypeIDs(n int) []int64 {
	out := make([]int64, n)
	return out
}

// toInt64 converts []int to []int64 (ONNX wants int64 tensors).
func toInt64(in []int) []int64 {
	out := make([]int64, len(in))
	for i, v := range in {
		out[i] = int64(v)
	}
	return out
}

// _ guards strings import for future Decode helper; keep minimal for now.
var _ = strings.TrimSpace
