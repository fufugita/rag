package embedder

import (
	"fmt"
	"sync"
)

// Pool embeds chunks concurrently across independent ORT sessions.
//
// Why: indexing is serial today — one session, one chunk at a time. ORT intra-op
// threads help one inference, but a 16-core box running a 4-thread session
// leaves 12 cores idle. A pool of sessions, each with its own intra-op threads,
// scales throughput without growing intra-op width (which thrashes on small
// chunks: the original 14-thread default measured ~400ms/embed and load 19+).
//
// Safety: every session is created with NewDynamicAdvancedSession, so each has
// its own arenas; nothing is shared between workers except the tokenizer, which
// is read-only after load. The ONNX environment stays process-global and is
// initialized once (initRuntime).
type Pool struct {
	sems   chan *Embedder
	closer sync.Once
}

// NewPool builds n independent embedders (n<=0 → 1). It fails if any session
// cannot be created: a partially-built pool would silently throttle.
func NewPool(modelDir string, n int) (*Pool, error) {
	if n <= 0 {
		n = 1
	}
	p := &Pool{sems: make(chan *Embedder, n)}
	built := make([]*Embedder, 0, n)
	for i := 0; i < n; i++ {
		e, err := New(modelDir)
		if err != nil {
			for _, b := range built {
				b.Close()
			}
			return nil, fmt.Errorf("pool session %d/%d: %w", i+1, n, err)
		}
		built = append(built, e)
	}
	for _, e := range built {
		p.sems <- e
	}
	return p, nil
}

// EmbedDocument is the pooled equivalent of Embedder.EmbedDocument.
func (p *Pool) EmbedDocument(text string) ([]float32, error) {
	e := <-p.sems
	defer func() { p.sems <- e }()
	return e.EmbedDocument(text)
}

// ModelVersion reports the model identity (all sessions share it).
func (p *Pool) ModelVersion() string {
	e := <-p.sems
	defer func() { p.sems <- e }()
	return e.ModelVersion()
}

// Close releases every session once.
//
// It does NOT close p.sems. Closing it looked tidy, but sems is the channel
// callers both take sessions from and return them to, so a Close racing an
// in-flight EmbedDocument turned `<-p.sems` into a read of the zero value: the
// next line, e.EmbedDocument, then dereferenced nil and took the process down
// with a SIGSEGV (observed 2026-11-25, 80 minutes into a full reindex, after a
// failed batch sent the caller into its shutdown path). Draining the channel
// instead leaves every session reachable, so a racing caller gets a real
// session rather than nil, and Close stays idempotent via the Once.
func (p *Pool) Close() {
	p.closer.Do(func() {
		for {
			select {
			case e := <-p.sems:
				if e != nil {
					e.Close()
				}
			default:
				return
			}
		}
	})
}
