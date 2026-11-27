//! Directory of peers' blocks (package C2): subscribes to every peer
//! daemon, applies snapshots and deltas per shard with gap detection and
//! single-shard resync, and answers `RemotePlane::locate`. Peer health and
//! back-off live here (peer-level only for transport failures).
