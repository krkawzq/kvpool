//! Composition root (package C1): owns the index, host pool, disks and
//! background workers, implements `iface::LocalPool` and starts the network
//! plane with `net::start`.
