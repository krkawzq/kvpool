//! Multiplexed protocol server (package C1): accepts Unix and TCP
//! connections, runs hello (version and schema checks, pool descriptors for
//! workers), dispatches requests per `iface`, writes replies out of order
//! and session events, and provides `iface::StreamSink` for subscriptions.
