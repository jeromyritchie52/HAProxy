package main

import (
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

// Conn represents a network connection.
type Conn struct {
	ID        int64
	CreatedAt time.Time
}

// Pool defines the interface for our connection pool.
type Pool interface {
	Get(threadID int) (*Conn, error)
	Put(threadID int, conn *Conn)
	Close()
}

// ShardedPool implements a connection pool with sharded locks to reduce contention.
// This simulates the per-thread idle connection pools to optimize locking.
type ShardedPool struct {
	shards    []*poolShard
	numShards int
	counter   int64
	closed    int32
}

type poolShard struct {
	mu    sync.Mutex
	conns []*Conn
}

// NewShardedPool creates a new ShardedPool with the specified number of shards.
func NewShardedPool(numShards int) *ShardedPool {
	shards := make([]*poolShard, numShards)
	for i := 0; i < numShards; i++ {
		shards[i] = &poolShard{
			conns: make([]*Conn, 0),
		}
	}
	return &ShardedPool{
		shards:    shards,
		numShards: numShards,
	}
}

// Get retrieves a connection from the pool. It first checks the thread-local shard.
// If empty, it attempts to steal a connection from other shards (fallback/sharing).
// If all shards are empty, it allocates a new connection.
func (p *ShardedPool) Get(threadID int) (*Conn, error) {
	if atomic.LoadInt32(&p.closed) == 1 {
		return nil, fmt.Errorf("pool is closed")
	}

	shardIdx := threadID % p.numShards
	localShard := p.shards[shardIdx]

	// 1. Try to acquire from the thread-local shard
	localShard.mu.Lock()
	if len(localShard.conns) > 0 {
		conn := localShard.conns[len(localShard.conns)-1]
		localShard.conns = localShard.conns[:len(localShard.conns)-1]
		localShard.mu.Unlock()
		return conn, nil
	}
	localShard.mu.Unlock()

	// 2. Fallback/Stealing: Try to steal from other shards
	for i := 1; i < p.numShards; i++ {
		siblingIdx := (shardIdx + i) % p.numShards
		siblingShard := p.shards[siblingIdx]

		if siblingShard.mu.TryLock() {
			if len(siblingShard.conns) > 0 {
				conn := siblingShard.conns[len(siblingShard.conns)-1]
				siblingShard.conns = siblingShard.conns[:len(siblingShard.conns)-1]
				siblingShard.mu.Unlock()
				return conn, nil
			}
			siblingShard.mu.Unlock()
		}
	}

	// 3. Allocate a new connection if none are available
	id := atomic.AddInt64(&p.counter, 1)
	return &Conn{
		ID:        id,
		CreatedAt: time.Now(),
	}, nil
}

// Put returns a connection to the thread-local shard.
func (p *ShardedPool) Put(threadID int, conn *Conn) {
	if atomic.LoadInt32(&p.closed) == 1 {
		return
	}

	shardIdx := threadID % p.numShards
	localShard := p.shards[shardIdx]

	localShard.mu.Lock()
	localShard.conns = append(localShard.conns, conn)
	localShard.mu.Unlock()
}

// Close closes the pool and releases all connections.
func (p *ShardedPool) Close() {
	if atomic.CompareAndSwapInt32(&p.closed, 0, 1) {
		for _, shard := range p.shards {
			shard.mu.Lock()
			shard.conns = nil
			shard.mu.Unlock()
		}
	}
}

func main() {
	fmt.Println("Starting Optimized Connection Pool Simulation...")

	numThreads := 8
	pool := NewShardedPool(numThreads)
	defer pool.Close()

	var wg sync.WaitGroup
	start := time.Now()

	// Simulate high concurrency workload
	for i := 0; i < numThreads; i++ {
		wg.Add(1)
		go func(threadID int) {
			defer wg.Done()
			for j := 0; j < 100000; j++ {
				conn, err := pool.Get(threadID)
				if err != nil {
					continue
				}
				pool.Put(threadID, conn)
			}
		}(i)
	}

	wg.Wait()
	duration := time.Since(start)

	fmt.Printf("Simulation completed in %v\n", duration)
	fmt.Printf("Total connections created: %d\n", atomic.LoadInt64(&pool.counter))
}