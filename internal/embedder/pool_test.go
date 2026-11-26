package embedder

import (
	"testing"
	"time"
)

// Close used to close the pool's session channel. That channel is both where
// callers take a session and where they put it back, so a Close racing an
// in-flight caller handed it the zero value and the next line — e.EmbedDocument
// — dereferenced nil. The SIGSEGV took down a full reindex 80 minutes in
// (2026-11-25). Close now drains the channel instead of closing it, so a racing
// caller gets a real session or blocks; it never gets nil.
func TestPool_CloseLeavesNoNilSession(t *testing.T) {
	pool := &Pool{sems: make(chan *Embedder, 2)}
	pool.sems <- &Embedder{}
	pool.sems <- &Embedder{}
	pool.Close()

	// Old Close: it ranged over both sessions and then closed the channel, so
	// this receive returns nil immediately. New Close: the channel stays open
	// and empty, so the receive blocks. A non-nil is fine; nil is the bug.
	select {
	case e := <-pool.sems:
		if e == nil {
			t.Fatal("received a nil session: Close closed the channel under an in-flight caller")
		}
	case <-time.After(100 * time.Millisecond):
		// blocked, which is the safe outcome
	}
}

func TestPool_CloseIsIdempotent(t *testing.T) {
	pool := &Pool{sems: make(chan *Embedder, 1)}
	pool.sems <- &Embedder{}
	pool.Close()
	pool.Close()
}

// ModelVersion takes a session from the pool. If every session is held by a
// concurrent EmbedDocument, it blocks. Callers must not call it from a path
// that the session holders are waiting on.
func TestPool_ModelVersionBlocksWhenSessionsHeld(t *testing.T) {
	p := &Pool{sems: make(chan *Embedder, 1)}
	p.sems <- &Embedder{}
	held, release := make(chan struct{}), make(chan struct{})
	go func() { e := <-p.sems; close(held); <-release; p.sems <- e }()
	<-held
	done := make(chan struct{})
	go func() { p.ModelVersion(); close(done) }()
	select {
	case <-done:
		t.Fatal("ModelVersion did not block while the only session was held; the deadlock premise is wrong")
	case <-time.After(200 * time.Millisecond):
	}
	close(release)
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("ModelVersion never returned after the session was released")
	}
}
