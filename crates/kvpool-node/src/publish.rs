//! Subscription publisher (package C2): drains index flips per shard,
//! folds them into `dir_delta` frames with `(base_seq, seq]`, streams
//! per-shard snapshots without a global lock, resets lagging shards instead
//! of dropping the connection, and forwards telemetry and node stats.
