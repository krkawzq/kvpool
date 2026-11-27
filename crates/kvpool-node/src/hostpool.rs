//! NUMA-partitioned host pool (package C1): memfd segments per NUMA node per
//! slot class, `mbind` and prefault, optional `MFD_HUGETLB`, descriptors for
//! worker sessions. The v1 single-class pool is in `v1-ref/hostpool.rs`.
