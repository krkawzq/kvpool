//! Disk tier (package C1): slot files with O_DIRECT + io_uring, read
//! priority without write starvation, recovery scan into
//! `BlockIndex::recover`, device-level fault isolation (an I/O error takes
//! only that device offline). v1: `v1-ref/slotfile.rs`, `v1-ref/io.rs`.
